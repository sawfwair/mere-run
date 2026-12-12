import Foundation
import MereRunGemmaModel
import MLX

enum Gemma4AcousticPrefixPrompt {
    static func expandedPromptTokens(
        _ tokens: [Int],
        softTokenCounts: [Int],
        audioTokenId: Int,
        boaTokenId: Int,
        eoaTokenId: Int
    ) throws -> [Int] {
        guard !softTokenCounts.isEmpty else { return tokens }
        let occurrences = tokens.count(where: { $0 == audioTokenId })
        let totalSoftTokens = softTokenCounts.reduce(0, +)
        if occurrences == totalSoftTokens {
            return tokens
        }
        guard occurrences == softTokenCounts.count else {
            throw Gemma4Error.unsupportedConfiguration(
                "Gemma4 acoustic prefix prompt has \(occurrences) audio placeholder(s) for \(softTokenCounts.count) clip(s)."
            )
        }

        var clipIndex = 0
        var expanded: [Int] = []
        expanded.reserveCapacity(tokens.count + totalSoftTokens + (softTokenCounts.count * 2))
        for token in tokens {
            guard token == audioTokenId else {
                expanded.append(token)
                continue
            }
            let count = softTokenCounts[clipIndex]
            expanded.append(boaTokenId)
            expanded.append(contentsOf: repeatElement(audioTokenId, count: count))
            expanded.append(eoaTokenId)
            clipIndex += 1
        }
        return expanded
    }

    static func mmTokenTypeIds(tokens: [Int], audioTokenId: Int) -> MLXArray {
        let values = tokens.map { token -> Int32 in
            token == audioTokenId ? 3 : 0
        }
        return MLXArray(values, [1, values.count])
    }

    static func concatenatedSoftTokens(_ clips: [ChatAudioSoftTokenClip]) throws -> MLXArray {
        guard let first = clips.first else {
            throw Gemma4Error.unsupportedConfiguration("Acoustic prefix prefill requires at least one audio clip.")
        }
        let hiddenSize = first.hiddenSize
        guard hiddenSize > 0 else {
            throw Gemma4Error.unsupportedConfiguration("Audio soft-token hidden size must be positive.")
        }
        var arrays: [MLXArray] = []
        arrays.reserveCapacity(clips.count)
        for clip in clips {
            guard clip.tokenCount > 0, clip.hiddenSize == hiddenSize else {
                throw Gemma4Error.unsupportedConfiguration(
                    "Inconsistent audio soft-token clip shape (\(clip.tokenCount)x\(clip.hiddenSize)); expected width \(hiddenSize)."
                )
            }
            let expectedBytes = clip.tokenCount * hiddenSize * MemoryLayout<Float>.stride
            guard clip.float32Data.count == expectedBytes else {
                throw Gemma4Error.unsupportedConfiguration(
                    "Audio soft-token byte count \(clip.float32Data.count) does not match expected \(expectedBytes)."
                )
            }
            let array = MLXArray(clip.float32Data, [1, clip.tokenCount, hiddenSize], type: Float.self)
            arrays.append(array)
        }
        return arrays.count == 1 ? arrays[0] : concatenated(arrays, axis: 1)
    }
}

extension Gemma4Generator {
    func acousticPrefixPrefill(
        model: any Gemma4CausalModel,
        promptTokens: [Int],
        audioSoftTokens: [ChatAudioSoftTokenClip],
        audioTokenId: Int,
        cache: [Gemma4AttentionCache],
        progressHandler: (@Sendable (ChatProgress) -> Void)?
    ) async throws -> Gemma4PrefillResult {
        guard !promptTokens.isEmpty else {
            throw Gemma4Error.unsupportedConfiguration("Prompt is empty after tokenization.")
        }

        progressHandler?(ChatProgress(
            stage: .encoding,
            message: "Prefilling \(promptTokens.count) acoustic-prefix tokens"
        ))
        let softTokens = try Gemma4AcousticPrefixPrompt.concatenatedSoftTokens(audioSoftTokens)
        let inputIds = MLXArray(promptTokens.map(Int32.init)).reshaped(1, promptTokens.count)
        let mmTokenTypeIds = Gemma4AcousticPrefixPrompt.mmTokenTypeIds(
            tokens: promptTokens,
            audioTokenId: audioTokenId
        )

        let logits: MLXArray
        if let textModel = model as? Gemma4TextCausalLM {
            logits = try textModel.forwardAudioSoftTokens(
                inputIds: inputIds,
                audioSoftTokens: softTokens,
                audioTokenId: audioTokenId,
                mmTokenTypeIds: mmTokenTypeIds,
                cache: cache,
                lastLogitsOnly: true
            )
        } else if let unifiedModel = model as? Gemma4UnifiedCausalLM {
            logits = try unifiedModel.forwardAudioSoftTokens(
                inputIds: inputIds,
                audioSoftTokens: softTokens,
                audioTokenId: audioTokenId,
                mmTokenTypeIds: mmTokenTypeIds,
                cache: cache,
                lastLogitsOnly: true
            )
        } else {
            throw Gemma4Error.unsupportedConfiguration(
                "Acoustic prefix prefill requires a Gemma4 text or unified causal model."
            )
        }
        try MLX.checkedEval(logits)
        await Task.yield()
        return Gemma4PrefillResult(logits: logits, hidden: nil, sharedKVStates: [:])
    }
}
