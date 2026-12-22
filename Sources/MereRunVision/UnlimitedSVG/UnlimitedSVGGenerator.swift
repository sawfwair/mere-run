#if !os(iOS)
import Foundation
import MereRunCore
import MereRunDecode
import MereRunUnlimitedSVGModel
import MLX
import MLXRandom
@preconcurrency import Tokenizers

public actor UnlimitedSVGGenerator {
    public init() {}

    public func vectorize(
        imageURL: URL, modelRoot: URL, maxTokens: Int = UnlimitedSVGResources.maximumOutputTokens,
        temperature: Float = 0, progress: (@Sendable (String) -> Void)? = nil
    ) async throws -> String {
        guard (1...UnlimitedSVGResources.maximumOutputTokens).contains(maxTokens),
              temperature.isFinite, (0...2).contains(temperature) else {
            throw UnlimitedSVGError.invalidOptions
        }
        let missing = UnlimitedSVGResources.missingFiles(root: modelRoot)
        guard missing.isEmpty else {
            throw UnlimitedSVGError.missingFiles(missing.map(\.lastPathComponent))
        }
        return try await MLXRequestStreams.withStream(isolation: self) {
            let tokenizer = try await AutoTokenizer.from(modelFolder: modelRoot)
            let instruction = tokenizer.encode(text: " SVG:", addSpecialTokens: false)
            let promptLength = 1 + UnlimitedSVGCheckpoint.visualTokens + instruction.count
            guard !instruction.isEmpty, promptLength + maxTokens <= UnlimitedSVGCheckpoint.context,
                  tokenizer.encode(text: "<image>", addSpecialTokens: false) == [UnlimitedSVGCheckpoint.imageToken],
                  tokenizer.bosTokenId == UnlimitedSVGCheckpoint.bos, tokenizer.eosTokenId == UnlimitedSVGCheckpoint.eos else {
                throw UnlimitedSVGError.invalidTokenizer
            }
            let pixels = try UnlimitedSVGImage.prepare(imageURL)
            try Task.checkCancellation()
            progress?("Loading Unlimited-SVG")
            let model = try UnlimitedSVGModel(
                tensors: UnlimitedSVGCheckpoint.load(from: modelRoot, shard: UnlimitedSVGResources.shard)
            )
            try Task.checkCancellation()
            progress?("Encoding the image and prefilling \(promptLength) positions")
            var logits = model.prefill(pixels: pixels, instruction: instruction)
            var output: [Int] = []
            for step in 0..<maxTokens {
                try Task.checkCancellation()
                let token = temperature == 0 ? argMax(logits).item(Int.self)
                    : MLXRandom.categorical(logits / temperature).item(Int.self)
                if token == UnlimitedSVGCheckpoint.eos { break }
                output.append(token)
                if output.count.isMultiple(of: 256) { progress?("Generated \(output.count) tokens") }
                if step + 1 < maxTokens { logits = model.decode(token) }
                if Memory.cacheMemory >= 1_073_741_824 { Memory.clearCache() }
            }
            return try UnlimitedSVGDocument.extract(from: tokenizer.decode(tokens: output, skipSpecialTokens: false))
        }
    }
}
#endif
