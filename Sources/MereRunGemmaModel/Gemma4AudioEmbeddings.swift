import Foundation
import MLX

/// Merges projected audio soft tokens into Gemma 4 token embeddings at `audioTokenId` slots
/// and masks per-layer-embedding token IDs at audio positions for E4B parity.
public enum Gemma4AudioEmbeddingMerger {
    public static func merge(
        textEmbeddings: MLXArray,
        audioSoftTokens: MLXArray,
        inputIds: MLXArray,
        audioTokenId: Int
    ) throws -> MLXArray {
        guard textEmbeddings.ndim == 3, audioSoftTokens.ndim == 3 else {
            throw Gemma4Error.unsupportedConfiguration(
                "Expected rank-3 textEmbeddings and audioSoftTokens."
            )
        }
        guard textEmbeddings.dim(0) == 1, audioSoftTokens.dim(0) == 1 else {
            throw Gemma4Error.unsupportedConfiguration(
                "Gemma4 audio soft-token merge expects batch size 1."
            )
        }
        guard textEmbeddings.dim(2) == audioSoftTokens.dim(2) else {
            throw Gemma4Error.unsupportedConfiguration(
                "Audio soft-token width \(audioSoftTokens.dim(2)) does not match text hidden width \(textEmbeddings.dim(2))."
            )
        }

        let tokenIds = inputIds.dtype == .int32 ? inputIds : inputIds.asType(.int32)
        MLX.eval(tokenIds)
        let values = tokenIds.asArray(Int32.self)
        let sequenceLength = textEmbeddings.dim(1)
        let marker = Int32(audioTokenId)

        var rows = [Int32]()
        rows.reserveCapacity(sequenceLength)
        var audioOffset = 0
        for value in values.prefix(sequenceLength) {
            if value == marker {
                rows.append(Int32(audioOffset))
                audioOffset += 1
            } else {
                rows.append(0)
            }
        }
        guard audioOffset == audioSoftTokens.dim(1) else {
            throw Gemma4Error.unsupportedConfiguration(
                "Prompt contains \(audioOffset) audio placeholder tokens but projector produced \(audioSoftTokens.dim(1)) soft tokens."
            )
        }
        guard audioOffset > 0 else {
            return textEmbeddings
        }

        let projected = take(audioSoftTokens, MLXArray(rows), axis: 1).asType(textEmbeddings.dtype)
        let audioMask = (tokenIds .== marker).expandedDimensions(axis: -1)
        return which(audioMask, projected, textEmbeddings)
    }

    public static func maskPerLayerTokenIds(_ inputIds: MLXArray, audioTokenId: Int) -> MLXArray {
        let tokenIds = inputIds.dtype == .int32 ? inputIds : inputIds.asType(.int32)
        return which(tokenIds .== Int32(audioTokenId), MLXArray(Int32(0)), tokenIds)
    }
}

extension Gemma4TextCausalLM {
    package func forwardAudioSoftTokens(
        inputIds: MLXArray,
        audioSoftTokens: MLXArray,
        audioTokenId: Int,
        mmTokenTypeIds: MLXArray? = nil,
        cache: [Gemma4AttentionCache]? = nil,
        lastLogitsOnly: Bool = false
    ) throws -> MLXArray {
        let tokenIds = inputIds.dtype == .int32 ? inputIds : inputIds.asType(.int32)
        let textEmbeddings = languageModel.embeddings(inputIds: tokenIds)
        let merged = try Gemma4AudioEmbeddingMerger.merge(
            textEmbeddings: textEmbeddings,
            audioSoftTokens: audioSoftTokens,
            inputIds: tokenIds,
            audioTokenId: audioTokenId
        )
        let perLayerTokenIds = Gemma4AudioEmbeddingMerger.maskPerLayerTokenIds(
            tokenIds,
            audioTokenId: audioTokenId
        )
        let output = languageModel.forwardDetailed(
            embeddings: merged,
            inputIds: perLayerTokenIds,
            cache: cache,
            mmTokenTypeIds: mmTokenTypeIds,
            captureSharedKV: false
        )
        let hidden = lastLogitsOnly ? output.hidden[0..., (-1)..., 0...] : output.hidden
        return applyFinalSoftcap(languageModel.embedTokens.asLinear(hidden))
    }
}

extension Gemma4UnifiedCausalLM {
    package func forwardAudioSoftTokens(
        inputIds: MLXArray,
        audioSoftTokens: MLXArray,
        audioTokenId: Int? = nil,
        mmTokenTypeIds: MLXArray? = nil,
        cache: [Gemma4AttentionCache]? = nil,
        lastLogitsOnly: Bool = false
    ) throws -> MLXArray {
        guard let resolvedAudioTokenId = audioTokenId ?? config.audioTokenId else {
            throw Gemma4Error.unsupportedConfiguration(
                "Gemma4 audio soft-token forward requires audio_token_id."
            )
        }
        let tokenIds = inputIds.dtype == .int32 ? inputIds : inputIds.asType(.int32)
        let textEmbeddings = languageModel.embeddings(inputIds: tokenIds)
        let merged = try Gemma4AudioEmbeddingMerger.merge(
            textEmbeddings: textEmbeddings,
            audioSoftTokens: audioSoftTokens,
            inputIds: tokenIds,
            audioTokenId: resolvedAudioTokenId
        )
        let perLayerTokenIds = Gemma4AudioEmbeddingMerger.maskPerLayerTokenIds(
            tokenIds,
            audioTokenId: resolvedAudioTokenId
        )
        let output = languageModel.forwardDetailed(
            embeddings: merged,
            inputIds: perLayerTokenIds,
            cache: cache,
            mmTokenTypeIds: mmTokenTypeIds,
            captureSharedKV: false
        )
        let hidden = lastLogitsOnly ? output.hidden[0..., (-1)..., 0...] : output.hidden
        return applyFinalSoftcap(languageModel.embedTokens.asLinear(hidden))
    }
}
