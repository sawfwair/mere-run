import Foundation
import MLX
import MLXNN

struct KandinskyImageSRBlock {
    private let attention: Attention
    private let feedForwardIn: Linear
    private let feedForwardOut: Linear
    private let modulation: MLXArray
    private let crossAttentionBias: MLXArray
    private let width: Int

    init(_ config: KandinskyImageSRConfiguration, _ weights: KandinskyImageSRWeights) throws {
        width = config.modelDim
        attention = try Attention(config, weights.prefixed("self_attention."))
        feedForwardIn = try weights.linear("feed_forward.in_layer", width, config.ffDim, bias: false)
        feedForwardOut = try weights.linear("feed_forward.out_layer", config.ffDim, width, bias: false)
        let steps = config.bakedTimesteps.count
        modulation = try weights.tensor("visual_modulation_table", [steps, width * 6])
        crossAttentionBias = try weights.tensor("xattn_bias_table", [steps, width], .float32)
    }

    func callAsFunction(_ input: MLXArray, rotary: KandinskyImageSRRotary, timestepIndex: Int) -> MLXArray {
        let parameters = modulation[timestepIndex].asType(.float32).split(parts: 6)
        let attentionInput = modulate(input, shift: parameters[0], scale: parameters[1])
        let attended = attention(attentionInput, rotary: rotary)
        let residual = (input.asType(.float32) + parameters[2] * attended.asType(.float32)).asType(.bfloat16)
        let biased = (residual.asType(.float32) + crossAttentionBias[timestepIndex]).asType(.bfloat16)
        let feedForwardInput = modulate(biased, shift: parameters[3], scale: parameters[4])
        let activated = gelu(feedForwardIn(feedForwardInput).asType(.float32)).asType(.bfloat16)
        let projected = feedForwardOut(activated)
        return (biased.asType(.float32) + parameters[5] * projected.asType(.float32)).asType(.bfloat16)
    }

    private func modulate(_ input: MLXArray, shift: MLXArray, scale: MLXArray) -> MLXArray {
        let normalized = MLXFast.layerNorm(input.asType(.float32), eps: 1e-5)
        return (normalized * (1 + scale) + shift).asType(.bfloat16)
    }

    private struct Attention {
        let query: Linear
        let key: Linear
        let value: Linear
        let output: Linear
        let queryNorm: MLXArray
        let keyNorm: MLXArray
        let headCount: Int
        let headDim: Int

        init(_ config: KandinskyImageSRConfiguration, _ weights: KandinskyImageSRWeights) throws {
            let width = config.modelDim
            headCount = config.headCount
            headDim = config.headDim
            query = try weights.linear("to_query", width, width)
            key = try weights.linear("to_key", width, width)
            value = try weights.linear("to_value", width, width)
            output = try weights.linear("out_layer", width, width)
            queryNorm = try weights.tensor("query_norm.weight", [headDim]).asType(.float32)
            keyNorm = try weights.tensor("key_norm.weight", [headDim]).asType(.float32)
        }

        func callAsFunction(_ input: MLXArray, rotary: KandinskyImageSRRotary) -> MLXArray {
            let queries = rotary.apply(normalize(heads(query(input)), weight: queryNorm))
            let keys = rotary.apply(normalize(heads(key(input)), weight: keyNorm))
            let attended = MLXFast.scaledDotProductAttention(
                queries: queries, keys: keys, values: heads(value(input)),
                scale: 1 / Foundation.sqrt(Float(headDim)), mask: nil
            )
            return output(attended.transposed(0, 2, 1, 3).reshaped(input.shape))
        }

        private func heads(_ projected: MLXArray) -> MLXArray {
            projected.reshaped(1, -1, headCount, headDim).transposed(0, 2, 1, 3)
        }

        private func normalize(_ projected: MLXArray, weight: MLXArray) -> MLXArray {
            MLXFast.rmsNorm(projected.asType(.float32), weight: weight, eps: Float.ulpOfOne).asType(.bfloat16)
        }
    }
}
