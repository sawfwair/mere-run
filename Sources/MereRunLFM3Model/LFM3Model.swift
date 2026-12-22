import Foundation
import MereRunDecode
import MLX
#if os(macOS)
import Metal
#endif

public struct LFM3DecodeStats: Sendable, Equatable {
    public enum Backend: String, Sendable { case mlx, metal }
    public enum DraftRanking: String, Sendable { case bpe, frequency }
    public internal(set) var backend: Backend = .mlx
    public let nodes: Int
    public let draftVocabulary: Int
    public let draftRanking: DraftRanking?
    public internal(set) var rounds = 0
    public internal(set) var treeRounds = 0
    public internal(set) var drafted = 0
    public internal(set) var accepted = 0
    public internal(set) var prefillSeconds: Double = 0
    public internal(set) var firstTokenSeconds: Double = 0
    public internal(set) var decodeSeconds: Double = 0
}

package struct LFM3Result {
    package let tokens: [Int]
    package let stats: LFM3DecodeStats
    package let ended: Bool
}

/// Weights live for the residency lifetime. Every generation has its own
/// histories, random stream and speculative state.
package final class LFM3Model {
    package let variant: LFM3Variant
    let target: LFM3Target
    let draft: LFM3Draft?
    private let root: URL
    private var vision: LFM3Vision?

    #if os(macOS)
    let native: LFM3MetalWeights?
    #endif

    package init(root: URL, variant: LFM3Variant, enableDraft: Bool, useMetal: Bool = true,
                 frequencyTable: URL? = nil) throws {
        self.root = root
        self.variant = variant
        let targetURL = root.appending(path: "target/\(variant.targetFile)")
        let base = try LFM3GGUF(url: targetURL, kind: .target, variant: variant, useMetal: useMetal)
        target = try LFM3Target(weights: base)
        if enableDraft {
            let directory = root.appending(path: "dflash2")
            let weights = try LFM3GGUF(url: directory.appending(path: variant.draftFile), kind: .draft, variant: variant, useMetal: useMetal)
            let vocabulary = try LFM3Vocabulary(variant: variant, directory: directory, frequencyTable: frequencyTable)
            draft = try LFM3Draft(weights: weights, embedding: target.embedding, vocabulary: vocabulary)
        } else {
            draft = nil
        }
        #if os(macOS)
        if useMetal, LFM3MetalQ4.supported, let device = MTLCreateSystemDefaultDevice() {
            native = try LFM3MetalWeights(gpu: .init(device: device), target: target, draft: draft, source: base)
        } else {
            native = nil
        }
        #endif
    }

    package func encodeImage(grid: LFM3ImageGrid, rgba: [UInt8]) throws -> MLXArray {
        guard variant == .vision else { throw LFM3Error("images require LFM3-VL-2B") }
        if let vision { return try vision.encode(grid: grid, rgba: rgba) }
        try LFM3ImageGrid.validateProcessor(at: root.appending(path: "processor_config.json"))
        let url = root.appending(path: "target/\(LFM3Variant.projectorFile)")
        let encoder = try LFM3Vision(weights: .init(url: url, kind: .projector, variant: variant))
        vision = encoder
        return try encoder.encode(grid: grid, rgba: rgba)
    }

    package func generate(
        prompt: [Int], imageFeatures: [MLXArray] = [], config: GenerationConfig, seed: UInt64?,
        nodes: Int = 15, stopOnEOS: Bool = true,
        emit: (Int) throws -> Bool = { _ in true }
    ) throws -> LFM3Result {
        guard !prompt.isEmpty, prompt.allSatisfy({ (0..<LFM3Variant.vocabulary).contains($0) }),
              config.maxTokens > 0, config.maxTokens <= variant.contextLength - prompt.count,
              (0...15).contains(nodes) else { throw LFM3Error("invalid token IDs, context budget or tree size") }
        let start = ProcessInfo.processInfo.systemUptime
        let withinDraftContext = prompt.count + config.maxTokens <= LFM3Variant.draftContext
        let draft = nodes > 0 && config.maxTokens > 1 && withinDraftContext ? self.draft : nil
        var stats = LFM3DecodeStats(nodes: draft == nil ? 0 : nodes, draftVocabulary: draft?.vocabulary.size ?? 0,
                                    draftRanking: draft?.ranking)
        let reservation = prompt.count + min(config.maxTokens, 256) + LFM3Variant.blockSize
        let history = target.makeHistory(reservation: reservation)
        let draftHistory = draft?.layers.map { _ in LFM3History(reservation: reservation) } ?? []
        var sampler = LFM3Sampler(config: config, seed: seed)
        var tokens = prompt
        var ended = false

        func record(_ token: Int) throws -> Bool {
            if stopOnEOS && token == LFM3Variant.eos {
                ended = true
                return false
            }
            tokens.append(token)
            ended = try !emit(token)
            return !ended && tokens.count - prompt.count < config.maxTokens
        }

        var anchor: Int = 0
        var cursor = 0
        let images = try Self.imageRows(prompt: prompt, features: imageFeatures)
        while cursor < prompt.count {
            try Task.checkCancellation()
            let end = min(cursor + 512, prompt.count)
            let embeddings = target.embedding[MLXArray(Array(prompt[cursor..<end]))]
            for (range, features) in images where range.overlaps(cursor..<end) {
                let slice = range.clamped(to: cursor..<end)
                let from = slice.lowerBound - range.lowerBound
                let to = slice.lowerBound - cursor
                embeddings[to..<(to + slice.count), 0...] = features[from..<(from + slice.count), 0...]
            }
            let pass = target.forward(embeddings, layout: .init(offset: cursor, count: end - cursor, tree: nil),
                                      history: history, capture: draft != nil)
            for layer in history { layer.commit() }
            if let features = pass.features, let draft {
                draft.append(features, offset: cursor, history: draftHistory)
            }
            MLX.eval((history + draftHistory).compactMap(\.past))
            if end == prompt.count {
                stats.prefillSeconds = ProcessInfo.processInfo.systemUptime - start
                let values = target.logits(pass.hidden[(-1)..., 0...])
                let initial = sampler.choices(logits: values, history: tokens[...], tree: nil)
                anchor = try sampler.choose(initial, row: 0)
            }
            cursor = end
        }
        let decodeStart = ProcessInfo.processInfo.systemUptime
        stats.firstTokenSeconds = decodeStart - start - stats.prefillSeconds
        var more = try record(anchor)
        var committed = [Int]()
        func makeVerifier() throws -> any LFM3Verifier {
            #if os(macOS)
            if more, withinDraftContext, let native, let width = LFM3MetalSampling.width(for: config) {
                stats.backend = .metal
                return try LFM3MetalDecode(native, history: history, draftHistory: draftHistory, prompt: prompt.count,
                                           config: config, width: width)
            }
            #endif
            return LFM3MLXVerifier(target: target, draft: draft, history: history, draftHistory: draftHistory,
                                   sampler: sampler)
        }
        let verifier = try makeVerifier()
        while more {
            try Task.checkCancellation()
            let remaining = config.maxTokens - (tokens.count - prompt.count)
            // The anchor is in the output but neither cache contains it yet.
            let (tree, choices) = try verifier.step(anchor: anchor, offset: cursor, budget: min(remaining, stats.nodes),
                                                     history: tokens.dropLast(), committed: committed)
            let priorCount = tokens.count
            let result = try tree.walk(choose: { try sampler.choose(choices, row: $0) }, emit: record)
            stats.rounds += 1
            if tree.tokens.count > 1 { stats.treeRounds += 1 }
            stats.drafted += tree.tokens.count - 1
            stats.accepted += min(result.committed.count - 1, tokens.count - priorCount)
            more = result.following != nil
            if let following = result.following {
                committed = result.committed
                cursor += result.committed.count
                anchor = following
            }
        }
        stats.decodeSeconds = ProcessInfo.processInfo.systemUptime - decodeStart
        return LFM3Result(tokens: Array(tokens.dropFirst(prompt.count)), stats: stats, ended: ended)
    }

    static func imageRows(prompt: [Int], features: [MLXArray]) throws -> [(Range<Int>, MLXArray)] {
        var result = [(Range<Int>, MLXArray)]()
        var start = 0
        for values in features {
            guard values.ndim == 2, values.dim(1) == 2048,
                  let position = prompt[start...].firstIndex(of: LFM3Variant.image),
                  values.dim(0) <= prompt.count - position else {
                throw LFM3Error("missing image placeholders")
            }
            start = position + values.dim(0)
            guard prompt[position..<start].allSatisfy({ $0 == LFM3Variant.image }) else {
                throw LFM3Error("image feature count disagrees with the prompt")
            }
            result.append((position..<start, values))
        }
        guard !prompt[start...].contains(LFM3Variant.image) else { throw LFM3Error("unbound image placeholder") }
        return result
    }
}
