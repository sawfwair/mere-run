import Foundation
import MLX
import MLXNN

package final class NemoChonkCache {
    let layers = NemoChonkCheckpoint.pattern.map { _ in MixerCache() }
    package init() {}
}

final class MixerCache {
    var state: MLXArray?
    var convolution = [String: MLXArray]()
    var keys: MLXArray?
    var values: MLXArray?
    var indexKeys: MLXArray?

    var arrays: [MLXArray] {
        [state, keys, values, indexKeys].compactMap { $0 } + convolution.values
    }
}

struct Weights {
    let storage: [String: MLXArray]
    var prefix = ""

    subscript(_ key: String) -> MLXArray {
        // All keys and dimensions are checked before loading the first tensor.
        storage[prefix + key]!
    }

    func group(_ key: String) -> Weights { Weights(storage: storage, prefix: prefix + key + ".") }

    func linear(_ x: MLXArray, _ key: String) -> MLXArray {
        matmul(x, self[key + ".weight"].T)
    }

    func norm(_ x: MLXArray, _ key: String) -> MLXArray {
        MLXFast.rmsNorm(x, weight: self[key + ".weight"], eps: 1e-5)
    }

    func read(_ streams: MLXArray, reader: String, norm name: String) -> MLXArray {
        let factors = sigmoid(self[reader + ".read_logit"].asType(.float32)).reshaped(-1, 1)
        let merged = (streams * factors).sum(axis: 1)
        return norm(merged.asType(self[name + ".weight"].dtype), name)
    }

    func write(_ streams: MLXArray, _ update: MLXArray, _ key: String) -> MLXArray {
        let writer = group(key + "_connection.writer")
        let retention = 1 - 0.1 * sigmoid(-writer["discount.retention_logit"].asType(.float32))
        let write = 2 * sigmoid(writer["write_logit"].asType(.float32))
        return streams * retention.reshaped(-1, 1) + update.expandedDimensions(axis: 1) * write.reshaped(-1, 1)
    }

    static func activate(_ x: MLXArray) -> MLXArray {
        let clamped = 16 * tanh(x.asType(.float32) / 16)
        return square(maximum(clamped, 0)).asType(x.dtype)
    }

    func dense(_ input: MLXArray) -> MLXArray {
        linear(Self.activate(linear(input, "w1")), "w2")
    }

    static func route(_ logits: MLXArray, bias: MLXArray, count: Int) -> (MLXArray, MLXArray) {
        let scores = sigmoid(logits.asType(.float32))
        let ids = argPartition(-(scores + bias), kth: count - 1, axis: -1)[.ellipsis, ..<count]
        let selected = takeAlong(scores, ids, axis: -1)
        return (ids, selected / selected.sum(axis: -1, keepDims: true) * 3.16)
    }

    func experts(_ x: MLXArray, _ key: String, _ ids: MLXArray) -> MLXArray {
        gatherQuantizedMM(x, self["experts.\(key).weight"], scales: self["experts.\(key).weight_scale"],
                          biases: nil, rhsIndices: ids, groupSize: 32, bits: 4, mode: .mxfp4)
    }

    func routed(_ shortcut: MLXArray) -> MLXArray {
        let logits = matmul(shortcut.asType(.float32), self["gate.weight"].asType(.float32).T)
        let (ids, scales) = Self.route(logits, bias: self["router_biases"], count: 10)
        let latent = linear(shortcut, "routed_expert_down_proj").reshaped(shortcut.dim(0), 1, 1, -1)
        let activated = Self.activate(experts(latent, "w1", ids))
        let output = experts(activated, "w2", ids).squeezed(axis: -2)
        let mixed = (output.asType(.float32) * scales.expandedDimensions(axis: -1)).sum(axis: 1)
        return linear(norm(mixed.asType(shortcut.dtype), "routed_expert_norm"), "routed_expert_up_proj")
    }
}

package final class NemoChonkModel {
    let weights: Weights

    init(weights: Weights) { self.weights = weights }

    package convenience init(root: URL) throws {
        self.init(weights: Weights(storage: try NemoChonkCheckpoint.read(root: root)))
    }

    package func embed(_ ids: MLXArray) -> MLXArray {
        weights["tok_embeddings.weight"].take(ids.flattened(), axis: 0)
    }

    package func forward(_ input: MLXArray, cache: NemoChonkCache, logits: Bool = true) throws -> MLXArray {
        let pattern = NemoChonkCheckpoint.pattern
        var streams = broadcast(input.asType(.float32).expandedDimensions(axis: 1), to: [input.dim(0), 3, input.dim(1)])
        for (i, kind) in pattern.enumerated() where kind != "E" {
            try Task.checkCancellation()
            let layer = weights.group("layers.\(i)")
            if kind == "-" {
                let x = layer.read(streams, reader: "ffn_connection.reader", norm: "ffn_norm")
                streams = layer.write(streams, layer.group("ffn.ffn").dense(x), "ffn")
                continue
            }
            let previous = streams
            let x = layer.read(streams, reader: "attention_connection.reader", norm: "attention_norm")
            let mixer = layer.group("attention")
            let state = cache.layers[i]
            let update = kind == "M" ? mixer.recurrent(x, state) : mixer.sparse(x, state)
            streams = layer.write(streams, update, "attention")
            if pattern[i + 1] == "E" {
                let shortcut = layer.read(previous, reader: "shortcut_moe_reader", norm: "shortcut_moe_pre_norm")
                let y = layer.read(streams, reader: "ffn_connection.reader", norm: "ffn_norm")
                let shared = layer.group("shared_experts").dense(y)
                streams = layer.write(streams, shared.asType(.float32) + layer.routed(shortcut), "ffn")
            }
            if input.dim(0) > 1 { eval([streams] + state.arrays) }
        }
        if !logits { eval(streams); return streams }
        let last = streams[(-1)...]
        let hidden = weights.read(last, reader: "wide_residual_readout", norm: "norm")
        return weights.linear(hidden, "output").asType(.float32).reshaped(1, 1, -1)
    }
}
