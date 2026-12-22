import Foundation
import MLX

struct LFM3Layer {
    enum Operator {
        case attention(LFM3Attention)
        case convolution(LFM3ShortConv)
    }
    let mixing: Operator
    let mlp: LFM3MLP
    let opNorm, afterOp, ffnNorm, afterFFN: MLXArray

    init(_ weights: LFM3GGUF, index: Int, type: LFM3Variant.Layer) throws {
        let p = "blk.\(index)."
        mixing = switch type {
        case .conv: try .convolution(LFM3ShortConv(weights, p))
        case .full, .sliding: try .attention(LFM3Attention(weights, p, kind: type == .full ? .full : .sliding))
        }
        mlp = try LFM3MLP(weights, p, width: 7680)
        opNorm = try weights.half(p + "attn_norm.weight", [2048])
        afterOp = try weights.half(p + "post_attention_norm.weight", [2048])
        ffnNorm = try weights.half(p + "ffn_norm.weight", [2048])
        afterFFN = try weights.half(p + "post_ffw_norm.weight", [2048])
    }

    func callAsFunction(_ x: MLXArray, layout: LFM3Layout, history: LFM3History) -> MLXArray {
        let normalized = MLXFast.rmsNorm(x, weight: opNorm, eps: 1e-5)
        let mixed = switch mixing {
        case .attention(let attention): attention(normalized, layout: layout, history: history)
        case .convolution(let convolution): convolution(normalized, layout: layout, history: history)
        }
        let residual = x + MLXFast.rmsNorm(mixed, weight: afterOp, eps: 1e-5)
        let feedForward = mlp(MLXFast.rmsNorm(residual, weight: ffnNorm, eps: 1e-5))
        return residual + MLXFast.rmsNorm(feedForward, weight: afterFFN, eps: 1e-5)
    }
}

struct LFM3Target {
    let embedding: MLXArray
    let layers: [LFM3Layer]
    let norm: MLXArray

    init(weights: LFM3GGUF) throws {
        embedding = try weights.embeddings()
        norm = try weights.half("output_norm.weight", [2048])
        layers = try LFM3Variant.layers.enumerated().map { index, type in
            try Task.checkCancellation()
            return try LFM3Layer(weights, index: index, type: type)
        }
    }

    func makeHistory(reservation: Int = 0) -> [LFM3History] {
        LFM3Variant.layers.map { kind in
            switch kind {
            case .conv: LFM3History(limit: 6)
            case .sliding: LFM3History(limit: 255)
            case .full: LFM3History(reservation: reservation)
            }
        }
    }

    struct Pass {
        let hidden: MLXArray
        let features: MLXArray?
    }

    func forward(_ embeddings: MLXArray, layout: LFM3Layout, history: [LFM3History], capture: Bool) -> Pass {
        var hidden = embeddings
        var features = [MLXArray]()
        for (index, layer) in layers.enumerated() {
            hidden = layer(hidden, layout: layout, history: history[index])
            if capture && LFM3Variant.layerIDs.contains(index) { features.append(hidden) }
        }
        return Pass(hidden: hidden, features: features.isEmpty ? nil : concatenated(features, axis: -1))
    }

    func logits(_ hidden: MLXArray) -> MLXArray {
        matmul(MLXFast.rmsNorm(hidden, weight: norm, eps: 1e-5), embedding.T)
    }
}
