import Foundation
import MereRunCore
@preconcurrency import MLX
import MLXNN
import MLXRandom

/// The released students all predict velocities with EMA weights, guidance 1
/// and Euler integration. The DMD-initialized student uses a different network
/// and timestep encoding from both mean-flow students.
struct FLiToSampler {
    struct Architecture {
        let width: Int
        let heads: Int
        let depth: Int
        let intermediate: Int

        static let meanFlow = Self(width: 1_536, heads: 24, depth: 30, intermediate: 3_072)
        static let flowMatching = Self(width: 1_152, heads: 16, depth: 28, intermediate: 3_072)
    }

    let variant: FLiToVariant
    let weights: FLiToWeights
    let model: Architecture

    init(variant: FLiToVariant, weights: FLiToWeights, architecture: Architecture? = nil) {
        self.variant = variant
        self.weights = weights
        model = architecture ?? (variant == .fourStepDMD ? .flowMatching : .meanFlow)
    }

    func sample(condition: MLXArray, seed: UInt64) throws -> MLXArray {
        let noise = MLXRandom.normal([8_192, 32], key: MLXRandom.key(seed))
        return try sample(condition: condition, noise: noise)
    }

    func sample(condition: MLXArray, noise: MLXArray) throws -> MLXArray {
        let position = try weights.tensor("pos_mtx", [noise.dim(0), model.width])
        let projection = "cond_embedder.y_proj"
        let hidden = try weights.linear(condition.asType(position.dtype), "\(projection).fc1", model.width)
        // Keep the FP16 operation boundaries in the reference GELU-tanh
        // projection. Fusing this expression changes the image context.
        let argument = Float(sqrt(2 / Double.pi)) * (hidden + 0.044715 * hidden ** 3)
        let activation = 0.5 * hidden * (1 + tanh(argument))
        let context = try weights.linear(activation, "\(projection).fc2", model.width)
        let flowMatching = variant == .fourStepDMD
        let positions = try flowMatching ? weights.linear(position, "pos_proj", model.width) : position
        MLX.eval(context, positions)

        // DMD starts at 1e-4. Build the FP32 grid with the same rounding as
        // MLX linspace before differencing consecutive endpoints.
        let times = MLX.linspace(flowMatching ? 0.0001 : 0.0, 1.0, count: variant.steps + 1).asArray(Float.self)
        var x = noise.asType(.float32)
        for (start, end) in zip(times, times.dropFirst()) {
            try Task.checkCancellation()
            let z = try weights.linear(x.asType(position.dtype), "z_proj", model.width)
            let velocity: MLXArray
            if flowMatching {
                let tokens = try weights.norm(z, "z_proj_ln") + positions
                velocity = try flowMatchingVelocity(tokens, context, time: start, channels: x.dim(-1))
            } else {
                velocity = try meanVelocity(z + positions, context, start: start, end: end, channels: x.dim(-1))
            }
            x = x + (end - start) * velocity.asType(.float32)
            MLX.eval(x)
        }
        let latents = x * 1.6464 + 0.0661
        MLX.eval(latents)
        return latents
    }

    private func meanVelocity(
        _ tokens: MLXArray, _ context: MLXArray, start: Float, end: Float, channels: Int
    ) throws -> MLXArray {
        let d = model.width
        let times = [("time_start", start), ("time_end", end), ("time_delta", end - start)]
        let embeddings = try times.map { name, time in
            let root = "time_embedder_dict.\(name)"
            let phase = try weights.tensor("\(root).freqs", [128]).asType(.float32) * time
            let features = MLX.concatenated([cos(phase), sin(phase)]).asType(tokens.dtype).reshaped(1, -1)
            let hidden = try weights.linear(features, "\(root).mlp.0", d)
            let embedding = try weights.linear(silu(hidden), "\(root).mlp.2", d)
            return MLX.broadcast(embedding, to: [32, d])
        }
        let time = try MLX.concatenated(embeddings, axis: 0) + weights.tensor("cond_pos_mtx", [96, d])
        var x = MLX.concatenated([tokens, context, time], axis: 0)
        for i in 0..<model.depth {
            try Task.checkCancellation()
            let block = "shared_blocks.\(i)"
            let attention = try weights.selfAttention(
                weights.rms(x, "\(block).norm1"), "\(block).attn", width: d, heads: model.heads
            )
            x = try x + weights.tensor("\(block).attn_scale", [d]) * attention
            let mlp = try feedForward(weights.rms(x, "\(block).norm2"), "\(block).mlp")
            x = try x + weights.tensor("\(block).mlp_scale", [d]) * mlp
            if i.isMultiple(of: 3) { MLX.eval(x) }
        }
        let final = "modality_final_layers.0"
        let output = try weights.rms(x[0..<tokens.dim(0)], "\(final).norm")
        return try weights.linear(output, "\(final).linear", channels)
    }

    private func flowMatchingVelocity(
        _ tokens: MLXArray, _ context: MLXArray, time: Float, channels: Int
    ) throws -> MLXArray {
        let d = model.width
        let phase = try weights.tensor("t_embedder.freq_bands", [32]) * MLXArray(time).asType(tokens.dtype)
        let features = MLX.concatenated([sin(phase), cos(phase)]).reshaped(1, -1)
        let hidden = try weights.linear(features, "t_proj.0", d)
        let embedding = try weights.linear(silu(hidden), "t_proj.2", d)
        let timeMods = try weights.linear(silu(embedding), "t0_proj.1", 6 * d).reshaped(6, d)
        var x = tokens
        for i in 0..<model.depth {
            try Task.checkCancellation()
            let block = "blocks.\(i)"
            let mod = try weights.tensor("\(block).scale_shift_table", [6, d]) + timeMods
            let query = MLXFast.layerNorm(x, eps: 1e-6) * (1 + mod[1]) + mod[0]
            x = try x + mod[2] * weights.selfAttention(query, "\(block).attn", width: d, heads: model.heads)
            x = try x + weights.crossAttention(x, context: context, "\(block).cross_attn", width: d, heads: model.heads)
            // This block uses the normalized cross-attention result for both
            // the MLP and its residual connection.
            x = MLXFast.layerNorm(x, eps: 1e-6)
            x = try x + mod[5] * feedForward(x * (1 + mod[4]) + mod[3], "\(block).mlp")
            if i.isMultiple(of: 3) { MLX.eval(x) }
        }
        let prefix = "final_layer.adaLN_modulation"
        let projected = try weights.linear(embedding, "\(prefix).0", d)
        let modulation = try weights.linear(silu(projected), "\(prefix).2", d * 2)
        let parts = MLX.split(modulation, parts: 2, axis: -1)
        let output = MLXFast.layerNorm(x, eps: 1e-6) * (1 + parts[1]) + parts[0]
        return try weights.linear(output, "final_layer.linear", channels)
    }

    private func feedForward(_ x: MLXArray, _ name: String) throws -> MLXArray {
        let gate = try weights.linear(x, "\(name).w1", model.intermediate, bias: false)
        let value = try weights.linear(x, "\(name).w3", model.intermediate, bias: false)
        return try weights.linear(silu(gate) * value, "\(name).w2", model.width)
    }
}
