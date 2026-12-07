import MereRunKVCache
import MereRunUnlimitedOCRModel
import MLX
import MLXFast

package final class UnlimitedSVGModel {
    private let vision: UnlimitedOCRVision
    private let weights: UnlimitedOCRWeights
    private let feedForward: UnlimitedOCRFeedForward
    private let cache = (0..<12).map { _ in KVCacheSimple() }

    package init(tensors: [String: MLXArray]) {
        let visionTensors = tensors.filter {
            $0.key.hasPrefix("model.sam_model.") || $0.key.hasPrefix("model.vision_model.")
                || $0.key.hasPrefix("model.projector.") || $0.key == "model.image_newline" || $0.key == "model.view_seperator"
        }
        vision = UnlimitedOCRVision(weights: UnlimitedOCRWeights(tensors: visionTensors))
        weights = UnlimitedOCRWeights(tensors: tensors.filter {
            visionTensors[$0.key] == nil && !$0.key.contains(".mlp.experts.")
        })
        feedForward = UnlimitedOCRFeedForward(
            weights: weights, tensors: tensors, moeLayers: 1..<12, expertCount: 64, expertsPerToken: 6
        )
    }

    package func prefill(pixels: MLXArray, instruction: [Int]) -> MLXArray {
        let grid = UnlimitedSVGCheckpoint.grid
        let image = vision.withNewlines(vision.encode(pixels), height: grid, width: grid)
        let separator = vision.weights.tensor("model.view_seperator").reshaped(1, -1)
        let prompt = concatenated([embed([UnlimitedSVGCheckpoint.bos]), image, separator, embed(instruction)], axis: 0)
        return forward(prompt)
    }

    package func decode(_ token: Int) -> MLXArray {
        forward(embed([token]))
    }

    private func embed(_ tokens: [Int]) -> MLXArray {
        weights.tensor("model.embed_tokens.weight").take(MLXArray(tokens), axis: 0)
    }

    private func forward(_ input: MLXArray) -> MLXArray {
        var hidden = input
        for (layer, kv) in cache.enumerated() {
            let path = "model.layers.\(layer)"
            let normalized = weights.rms(hidden, path + ".input_layernorm")
            hidden = hidden + attention(normalized, path: path + ".self_attn", cache: kv)
            let mlpInput = weights.rms(hidden, path + ".post_attention_layernorm")
            hidden = hidden + feedForward(mlpInput, layer: layer, prefix: path + ".mlp")
            eval(hidden)
        }
        let last = weights.rms(hidden[-1], "model.norm")
        return weights.linear(last, "lm_head").asType(.float32)
    }

    private func attention(_ input: MLXArray, path: String, cache: KVCacheSimple) -> MLXArray {
        let length = input.dim(0)
        let offset = cache.offset
        func project(_ name: String) -> MLXArray {
            weights.linear(input, path + "." + name + "_proj").reshaped(1, length, 10, 128).transposed(0, 2, 1, 3)
        }
        func rotate(_ value: MLXArray) -> MLXArray {
            MLXFast.RoPE(value, dimensions: 128, traditional: false, base: 10000, scale: 1, offset: offset)
        }
        let queries = rotate(project("q"))
        let (keys, values) = cache.update(keys: rotate(project("k")), values: project("v"))
        let output = MLXFast.scaledDotProductAttention(
            queries: queries, keys: keys, values: values, scale: 1 / Float(128).squareRoot(), mask: cache.makeMask(n: length)
        )
        return weights.linear(output.transposed(0, 2, 1, 3).reshaped(length, 1280), path + ".o_proj")
    }
}
