import Foundation
import MereRunCore
import MLX
import MLXFast
import MLXNN

/// Released Qwen3 DSpark companion. The target alone commits sampled tokens.
final class ACEMusicDrafter {
    private struct Configuration: Decodable {
        let architectures: [String]
        let hiddenSize: Int
        let intermediateSize: Int
        let numAttentionHeads: Int
        let numKeyValueHeads: Int
        let numHiddenLayers: Int
        let headDim: Int
        let blockSize: Int
        let maskTokenId: Int
        let vocabSize: Int
        let markovRank: Int
        let rmsNormEps: Float
        let ropeParameters: Rope
        let targetLayerIdsByDepth: [String: [Int]]
        let layerTypes: [String]
        let markovHeadType: String

        struct Rope: Decodable { let ropeTheta: Float }
    }

    struct Projection {
        let layer: QuantizedLinear

        init(_ weights: inout ACEMusicWeights, name: String, input: Int, output: Int, rows: MLXArray? = nil) throws {
            let dense = try weights.take(name + ".weight", [output, input], dtype: .bfloat16)
            layer = QuantizedLinear(weight: rows.map { dense[$0] } ?? dense, bias: nil, groupSize: 64, bits: 4, mode: .affine)
            eval(layer.parameters())
        }

        func callAsFunction(_ input: MLXArray) -> MLXArray { layer(input) }
    }

    private struct Block {
        let inputNorm: MLXArray
        let postNorm: MLXArray
        let qNorm: MLXArray
        let kNorm: MLXArray
        let q: Projection
        let k: Projection
        let v: Projection
        let o: Projection
        let gate: Projection
        let up: Projection
        let down: Projection
        let epsilon: Float
        let rope: RoPE
        let context = KVCacheSimple()

        init(_ weights: inout ACEMusicWeights, index: Int, rope: RoPE, epsilon: Float) throws {
            let base = "layers.\(index)."
            inputNorm = try weights.take(base + "input_layernorm.weight", [2048], dtype: .bfloat16)
            postNorm = try weights.take(base + "post_attention_layernorm.weight", [2048], dtype: .bfloat16)
            qNorm = try weights.take(base + "self_attn.q_norm.weight", [256], dtype: .bfloat16)
            kNorm = try weights.take(base + "self_attn.k_norm.weight", [256], dtype: .bfloat16)
            q = try Projection(&weights, name: base + "self_attn.q_proj", input: 2048, output: 2048)
            k = try Projection(&weights, name: base + "self_attn.k_proj", input: 2048, output: 512)
            v = try Projection(&weights, name: base + "self_attn.v_proj", input: 2048, output: 512)
            o = try Projection(&weights, name: base + "self_attn.o_proj", input: 2048, output: 2048)
            gate = try Projection(&weights, name: base + "mlp.gate_proj", input: 2048, output: 6144)
            up = try Projection(&weights, name: base + "mlp.up_proj", input: 2048, output: 6144)
            down = try Projection(&weights, name: base + "mlp.down_proj", input: 6144, output: 2048)
            self.rope = rope
            self.epsilon = epsilon
        }

        private func kv(_ input: MLXArray) -> (MLXArray, MLXArray) {
            let n = input.dim(1)
            let keys = k(input).reshaped(1, n, 2, 256).transposed(0, 2, 1, 3)
            let values = v(input).reshaped(1, n, 2, 256).transposed(0, 2, 1, 3)
            return (rope(MLXFast.rmsNorm(keys, weight: kNorm, eps: epsilon), offset: context.offset), values)
        }

        func append(_ input: MLXArray) {
            let (keys, values) = kv(input)
            let state = context.update(keys: keys, values: values)
            eval(state.0, state.1)
        }

        func callAsFunction(_ input: MLXArray) -> MLXArray {
            let norm = MLXFast.rmsNorm(input, weight: inputNorm, eps: epsilon)
            let count = norm.dim(1)
            let queries = q(norm).reshaped(1, count, 8, 256).transposed(0, 2, 1, 3)
            let q = rope(MLXFast.rmsNorm(queries, weight: qNorm, eps: epsilon), offset: context.offset)
            var (key, value) = kv(norm)
            if let (prefixK, prefixV) = context.committedVerificationState {
                key = concatenated([prefixK, key], axis: 2)
                value = concatenated([prefixV, value], axis: 2)
            }
            let attn = MLXFast.scaledDotProductAttention(queries: q, keys: key, values: value, scale: 0.0625, mask: .none)
            let residual = input + o(attn.transposed(0, 2, 1, 3).reshaped(1, count, 2048))
            let post = MLXFast.rmsNorm(residual, weight: postNorm, eps: epsilon)
            return residual + down(silu(gate(post)) * up(post))
        }
    }

    let taps: [Int]
    let blockSize: Int
    private let mask: Int
    private let blocks: [Block]
    private let embedding: QuantizedEmbedding
    private let markov: QuantizedEmbedding
    private let markovOut: Projection
    private let output: Projection
    private let fuse: Projection
    private let hiddenNorm: MLXArray
    private let norm: MLXArray
    private let epsilon: Float

    init(directory: URL, depth: Int, vocabulary: MLXArray) throws {
        let loader = JSONDecoder()
        loader.keyDecodingStrategy = .convertFromSnakeCase
        let settings = try loader.decode(Configuration.self, from: Data(contentsOf: directory.appendingPathComponent("config.json")))
        let taps = settings.targetLayerIdsByDepth[String(depth)] ?? []
        guard (1...3).contains(depth), taps.count == 5, taps == Array(Set(taps)).sorted(),
              taps.allSatisfy({ (0..<(16 + 8 * depth)).contains($0) }),
              settings.architectures == ["Qwen3DSparkModel"], settings.hiddenSize == 2048, settings.intermediateSize == 6144,
              settings.headDim == 256, settings.numAttentionHeads == 8, settings.numKeyValueHeads == 2, settings.blockSize == 8,
              settings.vocabSize == 280845, settings.markovRank == 256, settings.numHiddenLayers == 5,
              settings.markovHeadType == "vanilla", settings.layerTypes == Array(repeating: "full_attention", count: 5),
              (0..<settings.vocabSize).contains(settings.maskTokenId) else {
            throw ACEMusicError.invalidCheckpoint("Unsupported Flash DSpark model configuration.")
        }
        self.taps = taps
        self.blockSize = settings.blockSize
        self.mask = settings.maskTokenId
        self.epsilon = settings.rmsNormEps
        var weights = ACEMusicWeights(arrays: try loadArrays(url: directory.appendingPathComponent("model.safetensors")))
        let rope = RoPE(dimensions: 256, traditional: false, base: settings.ropeParameters.ropeTheta)
        blocks = try (0..<5).map { try Block(&weights, index: $0, rope: rope, epsilon: settings.rmsNormEps) }
        embedding = try QuantizedEmbedding(weight: weights.take("embed_tokens.weight", [settings.vocabSize, 2048], dtype: .bfloat16))
        markov = try QuantizedEmbedding(weight: weights.take("markov_head.markov_w1.weight", [settings.vocabSize, 256], dtype: .bfloat16))
        output = try Projection(&weights, name: "lm_head", input: 2048, output: settings.vocabSize, rows: vocabulary)
        markovOut = try Projection(&weights, name: "markov_head.markov_w2", input: 256, output: settings.vocabSize, rows: vocabulary)
        fuse = try Projection(&weights, name: "fc", input: 10240, output: 2048)
        hiddenNorm = try weights.take("hidden_norm.weight", [2048], dtype: .bfloat16)
        norm = try weights.take("norm.weight", [2048], dtype: .bfloat16)
        // Fixed proposal counts use the target acceptance test without the optional confidence predictor.
        _ = try weights.take("confidence_head.proj.weight", [1, 2304], dtype: .bfloat16)
        _ = try weights.take("confidence_head.proj.bias", [1], dtype: .bfloat16)
        try weights.finish()
        eval(embedding.parameters(), markov.parameters())
    }

    func append(features: [Int: MLXArray]) {
        let combined = concatenated(taps.compactMap { features[$0] }, axis: -1)
        let fused = MLXFast.rmsNorm(fuse(combined), weight: hiddenNorm, eps: epsilon)
        eval(fused)
        for layer in blocks { layer.append(fused) }
    }

    func predictions(anchor: Int, count: Int) -> MLXArray {
        let ids = [anchor] + Array(repeating: mask, count: blockSize - 1)
        let hidden = blocks.reduce(embedding(MLXArray(ids).reshaped(1, blockSize))) { $1($0) }
        return output(MLXFast.rmsNorm(hidden[0, 0..<count, 0...], weight: norm, eps: epsilon))
    }

    func bias(previous: Int) -> MLXArray {
        markovOut(markov(MLXArray([previous])))[0]
    }
}
