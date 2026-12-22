#if os(macOS)
import Foundation
import MereRunDecode
import MereRunTensor
import Metal
import MLX

/// The prompt is evaluated by MLX. Decode then uses one submission for the
/// complete draft and one for verification, with no layer-by-layer host reads.
final class LFM3MetalDecode: LFM3Verifier {
    typealias Pass = LFM3Metal.Pass

    struct Cache {
        let buffer: LFM3Buffer
        let dropped: Int
        let convolution: Bool

        init(_ device: any MTLDevice, _ history: LFM3History, prompt: Int, budget: Int) throws {
            guard let past = history.past, past.dtype == .float16 else { throw LFM3Error("missing prefill history") }
            convolution = past.ndim == 2
            dropped = convolution ? 0 : prompt - past.dim(2)
            let data = convolution ? past : contiguous(past.transposed(2, 0, 1, 3))
            let bytes = convolution ? 22 * 2048 * 2 : (prompt - dropped + budget + 16) * 1024 * 2
            buffer = try LFM3Buffer(device, bytes: bytes)
            withExtendedLifetime(data) {
                data.asData(access: .noCopyIfContiguous).data.withUnsafeBytes { source in
                    precondition(source.count <= buffer.storage.length)
                    buffer.storage.contents().copyMemory(from: source.baseAddress!, byteCount: source.count)
                }
            }
        }

        func commit(_ pass: Pass, path: LFM3Buffer, count: Int, offset: Int) {
            pass.call("commit_rows", [buffer, path], [UInt32(count), convolution ? .max : UInt32(offset - dropped)],
                      groups: convolution ? 2 : 1, threads: 256)
        }
    }

    let weights: LFM3MetalWeights
    let cache, context: [Cache]
    let sampling: LFM3MetalSampling
    let width: Int
    let config: GenerationConfig
    let nodes, windows, path, features, selected, logits: LFM3Buffer
    private let attentionBlocks: LFM3Buffer
    private static let blockThreshold = 1024
    private static let blockLength = 128

    /// Each row must use the same completed attention blocks as a serial
    /// step at its position. End the proposal before a block boundary. The
    /// verifier can still spend its full node budget on sibling branches.
    static func proposalDepth(offset: Int) -> Int {
        let next = max(blockThreshold, (offset / blockLength + 1) * blockLength)
        return min(LFM3Variant.blockSize - 1, next - offset - 1)
    }
    let hidden, normalized, projected, mixed, streams, inner, query: LFM3Buffer
    let dynamic, filtered, selector, candidates, scores: LFM3Buffer

    init(_ weights: LFM3MetalWeights, history: [LFM3History], draftHistory: [LFM3History],
         prompt: Int, config: GenerationConfig, width: Int) throws {
        self.weights = weights
        self.width = width
        self.config = config
        let device = weights.gpu.device
        cache = try history.map { try Cache(device, $0, prompt: prompt, budget: config.maxTokens) }
        context = try draftHistory.map { try Cache(device, $0, prompt: prompt, budget: config.maxTokens) }
        sampling = try .init(device)
        func rows(_ bytes: Int) throws -> LFM3Buffer { try .init(device, bytes: 16 * bytes) }
        nodes = try rows(3 * 4)
        windows = try rows(7 * 4)
        path = try rows(4)
        features = try rows(5 * 2048 * 2)
        selected = try rows(5 * 2048 * 2)
        logits = try rows(LFM3Variant.vocabulary * 4)
        hidden = try rows(2048 * 2)
        normalized = try rows(2048 * 2)
        projected = try rows(2048 * 2)
        mixed = try rows(2048 * 2)
        streams = try rows(2 * 7680 * 2)
        inner = try rows(7680 * 2)
        query = try rows(2048 * 2)
        let capacity = prompt + config.maxTokens + 16
        let blocks = capacity / Self.blockLength
        // Short requests never read the scratch binding.
        attentionBlocks = capacity < Self.blockThreshold ? query : try rows(16 * blocks * 132 * 4)
        dynamic = try rows(512 * 2)
        filtered = try rows(2048 * 2)
        selector = try rows(256 * 4)
        candidates = try rows(16 * 4)
        scores = try rows(256 * 4)
    }

    private enum Residual: UInt32 { case normalize, sandwich, add, embed }

    private func norm(_ pass: Pass, _ input: LFM3Buffer, _ mode: Residual, _ next: LFM3Buffer, rows: Int,
                      post: LFM3Buffer? = nil, tap: Int? = nil) {
        pass.call("residual_norm", [input, hidden, post ?? next, next, normalized, features, nodes],
                  [mode.rawValue, UInt32(tap ?? 5)], groups: rows, threads: 256)
    }

    private func mlp(_ pass: Pass, _ mlp: LFM3MetalWeights.MLP, x: LFM3Buffer, rows: Int) {
        mlp.gateUp.encode(pass, x, streams, rows: rows)
        pass.call("silu_gate", [streams, inner], [UInt32(mlp.width / 4)],
                  groups: mlp.width / 512, rows: rows, threads: 128)
        mlp.down.encode(pass, inner, projected, rows: rows)
    }

    private func attention(_ pass: Pass, _ value: LFM3MetalWeights.Attention,
                           x: LFM3Buffer, cache: Cache, offset: Int, rows: Int) {
        value.input.encode(pass, x, streams, rows: rows)
        let prefix = UInt32(offset - cache.dropped), stride = UInt32(value.input.width)
        pass.call("prepare_qkv", [streams, value.qNorm, value.kNorm, value.frequencies, nodes, query, cache.buffer],
                  [prefix, UInt32(offset), stride, 0], groups: 20, rows: rows)
        let blocked = value.kind != .sliding && prefix >= Self.blockThreshold
        let blocks = blocked ? Int(prefix) / Self.blockLength : 0
        let sizes: [UInt32] = [prefix, UInt32(rows), stride, value.kind == .sliding ? 256 : 0, UInt32(blocks)]
        if blocked {
            pass.call("attention_blocks", [query, cache.buffer, attentionBlocks], sizes, groups: 16, rows: blocks)
        }
        pass.call("attend", [query, cache.buffer, streams, nodes, mixed, attentionBlocks],
                  sizes, groups: 16, rows: rows, threads: 256)
        value.output.encode(pass, mixed, projected, rows: rows)
    }

    /// Consolidate target state and append only committed taps to draft K/V
    /// before the next masked block overwrites tentative draft keys and values.
    private func commit(_ pass: Pass, draft: LFM3MetalWeights.Draft, offset: Int, rows: Int) {
        for layer in cache { layer.commit(pass, path: path, count: rows, offset: offset) }
        pass.call("gather_taps", [features, path, selected], groups: 10, rows: rows, threads: 256)
        draft.fc.encode(pass, selected, projected, rows: rows)
        norm(pass, projected, .normalize, draft.contextNorm, rows: rows)
        draft.contextKV.encode(pass, normalized, streams, rows: rows)
        for (i, layer) in draft.layers.enumerated() {
            let value = layer.attention
            pass.call("prepare_qkv", [streams, value.qNorm, value.kNorm, value.frequencies, nodes, query, context[i].buffer],
                      [UInt32(offset), UInt32(offset), 5120, UInt32(i * 1024)], groups: 4, rows: rows)
        }
    }

    private func surround(_ pass: Pass, _ conv: LFM3MetalWeights.Dynamic, _ body: () -> Void) {
        conv.projection.encode(pass, normalized, dynamic, rows: 16)
        pass.call("dynamic_conv", [normalized, conv.base, dynamic, filtered], [0], groups: 2, rows: 16, threads: 256)
        body()
        pass.call("dynamic_conv", [projected, conv.base, dynamic, filtered], [1], groups: 2, rows: 16, threads: 256)
    }

    private func propose(_ pass: Pass, draft: LFM3MetalWeights.Draft, offset: Int) {
        let layers = draft.layers
        norm(pass, weights.embedding, .embed, layers[0].inputNorm, rows: 16)
        for (index, layer) in layers.enumerated() {
            surround(pass, layer.attentionConv) {
                attention(pass, layer.attention, x: filtered, cache: context[index], offset: offset, rows: 16)
            }
            norm(pass, filtered, .add, layer.mlpNorm, rows: 16)
            surround(pass, layer.mlpConv) {
                mlp(pass, layer.mlp, x: filtered, rows: 16)
            }
            let next = index + 1 < layers.count ? layers[index + 1].inputNorm : draft.norm
            norm(pass, filtered, .add, next, rows: 16)
        }
        draft.head.encode(pass, normalized, logits, rows: 16)
        pass.call("tied_head", [normalized, draft.projection, selector], [256], groups: 8)
        sampling.select(pass, logits: logits.skipping(bytes: draft.size * 4), rows: 15,
                        vocabulary: draft.size, k: 16)
        pass.call("conditional", [sampling.ids, sampling.values, draft.vocabulary, nodes, selector,
                                  draft.predecessors, draft.successors, candidates, scores],
                  groups: 16, rows: 15, threads: 512)
    }

    private func target(_ pass: Pass, offset: Int, rows: Int) {
        let layers = weights.layers
        norm(pass, weights.embedding, .embed, layers[0].opNorm, rows: rows)
        for (index, layer) in layers.enumerated() {
            switch layer.mixing {
            case .attention(let value):
                attention(pass, value, x: normalized, cache: cache[index], offset: offset, rows: rows)
            case .convolution(let input, let kernel, let output):
                input.encode(pass, normalized, streams, rows: rows)
                pass.call("short_conv", [streams, kernel, cache[index].buffer, windows, mixed],
                          groups: 8, rows: rows, threads: 256)
                output.encode(pass, mixed, projected, rows: rows)
            }
            norm(pass, projected, .sandwich, layer.ffnNorm, rows: rows, post: layer.afterOp)
            mlp(pass, layer.mlp, x: normalized, rows: rows)
            let next = index + 1 < layers.count ? layers[index + 1].opNorm : weights.norm
            norm(pass, projected, .sandwich, next, rows: rows, post: layer.afterFFN,
                 tap: LFM3Variant.layerIDs.firstIndex(of: index))
        }
    }

    func verify(_ tree: LFM3Tree, offset: Int, history: ArraySlice<Int>,
                advanceConvolution: Bool = false) throws -> LFM3Sampler.Choices {
        var layout = [UInt32]()
        for (token, path) in zip(tree.tokens, tree.paths) {
            layout.append(UInt32(token))
            layout.append(UInt32(path.count - 1))
            layout.append(path.reduce(0) { $0 | (1 << $1) })
        }
        nodes.write(layout)
        windows.write(tree.convolutionRows.map(UInt32.init))
        let count = tree.tokens.count
        try weights.gpu.submit { pass in
            if advanceConvolution {
                // A serial K/V row is already in place. Only the short
                // convolution needs to shift its six-token window.
                for layer in cache where layer.convolution {
                    layer.commit(pass, path: path, count: 1, offset: offset - 1)
                }
            }
            target(pass, offset: offset, rows: count)
            weights.head.encode(pass, normalized, logits)
            sampling.penalize(pass, logits: logits, config: config, history: history, tree: tree)
            sampling.select(pass, logits: logits, rows: count, vocabulary: LFM3Variant.vocabulary, k: width)
        }
        return try sampling.choices(rows: count, k: width)
    }

    func step(anchor: Int, offset: Int, budget: Int, history: ArraySlice<Int>, committed: [Int])
        throws -> (LFM3Tree, LFM3Sampler.Choices) {
        path.write(committed.map(UInt32.init))
        guard let draft = weights.draft, !context.isEmpty else {
            let tree = LFM3Tree(anchor: anchor)
            return (tree, try verify(tree, offset: offset, history: history, advanceConvolution: !committed.isEmpty))
        }
        let depth = Self.proposalDepth(offset: offset)
        let ids: [UInt32] = (0..<16).flatMap { i in
            [UInt32(i == 0 ? anchor : LFM3Variant.pad), UInt32(i), UInt32(65535)]
        }
        nodes.write(ids)
        try weights.gpu.submit { pass in
            if !committed.isEmpty { commit(pass, draft: draft, offset: offset - committed.count, rows: committed.count) }
            if depth > 0 { propose(pass, draft: draft, offset: offset) }
        }
        let proposal = DFlash2CandidateSelector.buildTree(anchor: anchor,
            candidates: candidates.read(UInt32.self, count: depth * 16).map(Int.init),
            scores: scores.read(Float.self, count: depth * 16 * 16), depthCount: depth, candidateCount: 16, nodeBudget: budget)
        let tree = LFM3Tree(proposal)
        return (tree, try verify(tree, offset: offset, history: history))
    }
}
#endif
