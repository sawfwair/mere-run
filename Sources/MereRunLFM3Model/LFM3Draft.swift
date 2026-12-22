import Foundation
import MereRunTensor
import MLX

struct LFM3DraftConvolution {
    let projection: LFM3Linear
    let base: MLXArray

    init(_ weights: LFM3GGUF, _ prefix: String) throws {
        projection = try weights.linear(prefix + "_proj", 2048, 512)
        base = try weights.half(prefix + "_base", [2, 2, 2048])
    }

    /// Both dynamic kernels come from the same normalized sublayer input.
    /// This causal convolution is local to the masked block, never the prompt.
    func surrounding(_ x: MLXArray, body: (MLXArray) -> MLXArray) -> MLXArray {
        let dynamic = projection(x).reshaped(1, x.dim(0), 2, 2, 128)
        func apply(_ values: MLXArray, side: Int) -> MLXArray {
            dflash2GroupedDynamicConvolution(
                hidden: values.expandedDimensions(axis: 0), dynamic: dynamic[0..., 0..., side, 0..., 0...],
                base: base[side], groupSize: 16
            ).squeezed(axis: 0)
        }
        return apply(body(apply(x, side: 0)), side: 1)
    }
}

struct LFM3DraftLayer {
    let attention: LFM3Attention
    let mlp: LFM3MLP
    let attentionConv, mlpConv: LFM3DraftConvolution
    let inputNorm, mlpNorm: MLXArray

    init(_ weights: LFM3GGUF, index: Int) throws {
        let p = "blk.\(index)."
        attention = try LFM3Attention(weights, p, kind: .draft)
        mlp = try LFM3MLP(weights, p, width: 6144)
        attentionConv = try LFM3DraftConvolution(weights, p + "attn_conv")
        mlpConv = try LFM3DraftConvolution(weights, p + "ffn_conv")
        inputNorm = try weights.half(p + "attn_norm.weight", [2048])
        mlpNorm = try weights.half(p + "ffn_norm.weight", [2048])
    }

    func callAsFunction(_ x: MLXArray, layout: LFM3Layout, history: LFM3History) -> MLXArray {
        let attn = attentionConv.surrounding(MLXFast.rmsNorm(x, weight: inputNorm, eps: 1e-5)) {
            attention($0, layout: layout, history: history)
        }
        let residual = x + attn
        return residual + mlpConv.surrounding(MLXFast.rmsNorm(residual, weight: mlpNorm, eps: 1e-5)) { mlp($0) }
    }
}

struct LFM3Draft {
    let fc, contextKV: LFM3Linear
    let contextNorm, norm: MLXArray
    let layers: [LFM3DraftLayer]
    let selector: DFlash2CandidateSelector
    let head: LFM3Linear
    let vocabulary: MLXArray
    let ranking: LFM3DecodeStats.DraftRanking

    init(weights: LFM3GGUF, embedding: MLXArray, vocabulary: LFM3Vocabulary) throws {
        fc = try weights.linear("fc", 5 * 2048, 2048)
        contextNorm = try weights.half("enc.output_norm.weight", [2048])
        norm = try weights.half("output_norm.weight", [2048])
        layers = try (0..<5).map { try LFM3DraftLayer(weights, index: $0) }
        let matrices = (0..<5).flatMap { i in [("blk.\(i).attn_k", 512), ("blk.\(i).attn_v", 512)] }
        contextKV = try weights.fused("", input: 2048, matrices)
        let projection = try LFM3Linear.unpack(blocks: weights.array("selector_hidden.weight", .q4, [256, 2048]), input: 2048)
        let hidden = dequantized(projection.weight, scales: projection.scales, biases: -8 * projection.scales,
                                 groupSize: 32, bits: 4)
        MLX.eval(hidden)
        selector = try DFlash2CandidateSelector(projection: hidden,
            predecessors: weights.codebook("selector_predecessor.weight"),
            successors: weights.codebook("selector_successor.weight"), topK: 16)

        ranking = vocabulary.ranking
        self.vocabulary = MLXArray(vocabulary.ids)
        let shortlist = embedding[self.vocabulary]
        #if os(macOS)
        if weights.useMetal, LFM3MetalQ4.supported {
            head = .metal(.init(shortlist: shortlist))
            return
        }
        #endif
        let q4 = quantized(shortlist, groupSize: 32, bits: 4)
        guard let biases = q4.biases else { throw LFM3Error("missing draft head biases") }
        head = .affine(weight: q4.wq, scales: q4.scales, biases: biases)
        MLX.eval(q4.wq, q4.scales, biases)
    }

    /// Only committed target features enter draft K/V. The masked block's
    /// keys and values are temporary and never participate in a later round.
    func append(_ features: MLXArray, offset: Int, history: [LFM3History]) {
        let layout = LFM3Layout(offset: offset, count: features.dim(0), tree: nil)
        let kv = contextKV(MLXFast.rmsNorm(fc(features), weight: contextNorm, eps: 1e-5))
        for (i, layer) in layers.enumerated() {
            let projected = kv[0..., (i * 1024)..<((i + 1) * 1024)]
            _ = history[i].stage(layer.attention.keyValue(projected, layout: layout))
            history[i].commit()
        }
    }

    func propose(anchor: Int, offset: Int, history: [LFM3History], embedding: MLXArray, nodes: Int) -> LFM3Tree {
        let count = LFM3Variant.blockSize
        let layout = LFM3Layout(offset: offset, count: count, tree: nil)
        let ids = [anchor] + Array(repeating: LFM3Variant.pad, count: count - 1)
        var x = embedding[MLXArray(ids)]
        for (i, layer) in layers.enumerated() {
            x = layer(x, layout: layout, history: history[i])
        }
        let hidden = MLXFast.rmsNorm(x[1..., 0...], weight: norm, eps: 1e-5)
        return LFM3Tree(selector.tree(hidden: hidden.expandedDimensions(axis: 0),
                                       logits: head(hidden).expandedDimensions(axis: 0), anchor: anchor,
                                       nodeBudget: nodes, vocabulary: vocabulary))
    }
}
