import AudioCodecs
import Foundation
import MLX
import Tokenizers

package struct FishReply: Encodable, Sendable {
    package let text: String
    package let generatedTokens: Int
    package let finishReason: String
    package let audioTokens: Int
}

package final class FishThinker {
    private let model: FishModel
    private let turnWorker: FishTurnWorker?
    private let tokenizer: any Tokenizer
    private let mel = MelSpectrogram()
    private var history = [MLXArray]()

    package var cachedBanks: Int { model.cachedBanks }

    package func reset() { history.removeAll() }

    package init(root: URL, expertCache: URL? = nil, turnWorker: FishTurnWorker? = nil) async throws {
        self.turnWorker = turnWorker
        let config = try FishConfiguration.load(root)
        guard config.component == .thinker else { throw FishError("Expected Thinker.") }
        tokenizer = try await AutoTokenizer.from(modelFolder: root)
        guard tokenizer.convertTokenToId("<|audio_start|>") == 248070,
              tokenizer.convertTokenToId("<|audio_end|>") == 248071,
              tokenizer.convertTokenToId("<|audio_pad|>") == 248076,
              tokenizer.convertTokenToId("<|im_end|>") == 248046 else {
            throw FishError("Incompatible Thinker tokenizer.")
        }
        model = try FishModel.load(root, config: config, expertCache: expertCache, realtime: turnWorker != nil)
    }

    static func padding(for sampleCount: Int) throws -> Int {
        let padding = (640 - sampleCount % 640) % 640
        guard FishAudioEncoder.tokens(frames: (sampleCount + padding) / 160 - 3) <= 32000 else {
            throw FishError("Audio exceeds 32,000 encoder positions.")
        }
        return padding
    }

    static func features(_ pcm: [Float], mel: MelSpectrogram) throws -> MLXArray {
        guard !pcm.isEmpty, pcm.allSatisfy(\.isFinite) else { throw FishError("Expected nonempty finite PCM.") }
        let padding = try padding(for: pcm.count)
        return mel.nonCentered(pcm + Array(repeating: 0, count: padding), dropLast: true)
    }

    private func embed(_ text: String) throws -> MLXArray {
        let ids = tokenizer.encode(text: text, addSpecialTokens: false)
        guard !ids.isEmpty, ids.count <= 262144, ids.allSatisfy({ (0..<252288).contains($0) }) else {
            throw FishError("Invalid prompt tokens.")
        }
        return model.embed(ids)
    }

    /// Keep prior user audio and visible responses, never prior reasoning or its cache.
    package func reply(to pcm: [Float], system: String?, maxTokens: Int, temperature: Float) throws -> FishReply {
        guard (1...262144).contains(maxTokens), temperature >= 0, temperature.isFinite,
              let head = model.head else { throw FishError("Invalid Thinker generation settings.") }
        var prompt = history
        if prompt.isEmpty, let system, !system.isEmpty {
            prompt.append(try embed("<|im_start|>system\n\(system)<|im_end|>\n"))
        }
        let audio = try model.encoder(Self.features(pcm, mel: mel))
        MLX.eval(audio)
        let suffix = try embed("<|audio_end|><|im_end|>\n<|im_start|>assistant\n")
        prompt += [try embed("<|im_start|>user\n<|audio_start|>"), audio, suffix]
        let thinking = try embed("<think>\n")
        let length = prompt.reduce(thinking.dim(1)) { $0 + $1.dim(1) }
        guard length <= 262144 - maxTokens else { throw FishError("Conversation exceeds the context window.") }
        let cache = model.backbone.makeCache()
        let input = concatenated(prompt + [thinking], axis: 1)
        var hidden = input
        for i in stride(from: 0, to: length, by: 128) {
            turnWorker?.waitForFrame()
            try Task.checkCancellation()
            hidden = model.backbone(input[0..., i..<min(i + 128, length)], cache: cache)
        }
        var generated = [Int]()
        var stopped = false
        for i in 0..<maxTokens {
            turnWorker?.waitForFrame()
            try Task.checkCancellation()
            let logits = head(hidden[0, -1]).asType(.float32)
            let token = try Self.sample(logits, temperature: temperature)
            if token == 248046 || token == 248044 {
                stopped = true
                break
            }
            generated.append(token)
            if i + 1 < maxTokens { hidden = model.backbone(model.embed([token]), cache: cache) }
        }
        let raw = tokenizer.decode(tokens: generated, skipSpecialTokens: false)
        let text = Self.visibleReply(raw)
        if !text.isEmpty {
            history = prompt + [try embed("\(text)<|im_end|>\n")]
        }
        return FishReply(text: text, generatedTokens: generated.count, finishReason: stopped ? "stop" : "length",
                         audioTokens: audio.dim(1))
    }

    static func visibleReply(_ raw: String) -> String {
        guard let close = raw.range(of: "</think>", options: .backwards) else { return "" }
        return raw[close.upperBound...].trimmingCharacters(in: .whitespacesAndNewlines)
    }

    static func sample(_ logits: MLXArray, temperature: Float) throws -> Int {
        if temperature == 0 { return logits.argMax().item(Int.self) }
        let ids = MLX.argPartition(-logits, kth: 29, axis: -1)[..<30]
        let scores = logits[ids].asArray(Float.self)
        let order = scores.indices.sorted { scores[$0] > scores[$1] }
        guard let top = order.first, scores[top].isFinite else { throw FishError("Non-finite language logits.") }
        let weights = scores.map { exp(Double(($0 - scores[top]) / temperature)) }
        let threshold = weights.reduce(0, +) * 0.9
        var total = 0.0
        var kept = [Int]()
        for i in order {
            total += weights[i]
            kept.append(i)
            if total >= threshold { break }
        }
        var draw = Double.random(in: 0..<total)
        for i in kept {
            draw -= weights[i]
            if draw < 0 { return ids[i].item(Int.self) }
        }
        return ids[top].item(Int.self)
    }
}
