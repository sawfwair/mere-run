import MLX
import MLXNN

struct CohereWeights {
    let arrays: [String: MLXArray]
    var prefix = ""

    func child(_ name: String) -> Self {
        Self(arrays: arrays, prefix: prefix + name + ".")
    }

    func tensor(_ name: String, _ shape: [Int]) throws -> MLXArray {
        let key = prefix + name
        guard let array = arrays[key], array.shape == shape, array.dtype == .bfloat16 else {
            throw CohereASRCheckpointError.invalidTensor(key)
        }
        return array
    }

    func linear(_ name: String, _ input: Int, _ output: Int, bias: Bool = false) throws -> Linear {
        let layer = child(name)
        return try Linear(weight: layer.tensor("weight", [output, input]),
                          bias: bias ? layer.tensor("bias", [output]) : nil)
    }

    func norm(_ name: String, _ width: Int, _ epsilon: Float) throws -> (MLXArray) -> MLXArray {
        let weight = try child(name).tensor("weight", [width])
        return { MLXFast.rmsNorm($0, weight: weight, eps: epsilon) }
    }

    func conv1D(_ name: String, _ input: Int, _ output: Int, kernel: Int = 1, groups: Int = 1,
                dilation: Int = 1) throws -> (MLXArray) -> MLXArray {
        let layer = child(name)
        let weight = try layer.tensor("weight", [output, input / groups, kernel]).transposed(0, 2, 1)
        let bias = try layer.tensor("bias", [output])
        return { conv1d($0, weight, padding: kernel / 2 * dilation, dilation: dilation, groups: groups) + bias }
    }
}

struct CohereFeedForward {
    let gate: Linear
    let up: Linear
    let down: Linear

    init(_ weights: CohereWeights, _ config: CohereASRConfig.Stack, bias: Bool = false) throws {
        let width = config.hiddenSize
        let inner = config.intermediateSize
        gate = try weights.linear("gate_proj", width, inner, bias: bias)
        up = try weights.linear("up_proj", width, inner, bias: bias)
        down = try weights.linear("down_proj", inner, width, bias: bias)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        down(silu(gate(x)) * up(x))
    }
}

struct CohereAttention {
    typealias KV = (keys: MLXArray, values: MLXArray)

    enum Layout {
        case encoder
        case decoder
        case cross
    }

    let q: Linear
    let k: Linear
    let v: Linear
    let out: Linear
    let qNorm: (MLXArray) -> MLXArray
    let kNorm: (MLXArray) -> MLXArray
    let heads: Int
    let kvHeads: Int
    let dimensions: Int
    let ropeBase: Float

    init(_ weights: CohereWeights, _ config: CohereASRConfig.Stack, layout: Layout) throws {
        heads = config.numAttentionHeads
        kvHeads = layout == .decoder ? config.numKeyValueHeads ?? heads : heads
        dimensions = config.dimensions
        ropeBase = config.ropeParameters.ropeTheta
        let width = config.hiddenSize
        let names = layout == .encoder ? ["linear_q", "linear_k", "linear_v", "linear_out"]
            : ["q_proj", "k_proj", "v_proj", "o_proj"]
        q = try weights.linear(names[0], width, heads * dimensions)
        k = try weights.linear(names[1], width, kvHeads * dimensions)
        v = try weights.linear(names[2], width, kvHeads * dimensions)
        out = try weights.linear(names[3], heads * dimensions, width, bias: layout == .encoder)
        qNorm = try weights.norm("q_norm", dimensions, config.rmsNormEps)
        kNorm = try weights.norm("k_norm", dimensions, config.rmsNormEps)
    }

    func query(_ x: MLXArray, position: Int? = nil) -> MLXArray {
        rotate(qNorm(q(x).reshaped(1, -1, heads, dimensions)).transposed(0, 2, 1, 3), position: position)
    }

    func keyValue(_ x: MLXArray, position: Int? = nil) -> KV {
        let keys = kNorm(k(x).reshaped(1, -1, kvHeads, dimensions)).transposed(0, 2, 1, 3)
        let values = v(x).reshaped(1, -1, kvHeads, dimensions).transposed(0, 2, 1, 3)
        return (rotate(keys, position: position), values)
    }

    private func rotate(_ x: MLXArray, position: Int?) -> MLXArray {
        guard let position else { return x }
        return MLXFast.RoPE(x, dimensions: dimensions, traditional: false, base: ropeBase, scale: 1, offset: position)
    }

    func attend(_ query: MLXArray, _ kv: KV, mask: MLXFast.ScaledDotProductAttentionMaskMode = .none) -> MLXArray {
        let output = MLXFast.scaledDotProductAttention(
            queries: query, keys: kv.keys, values: kv.values, scale: 1 / Float(dimensions).squareRoot(), mask: mask)
        return out(output.transposed(0, 2, 1, 3).reshaped(1, -1, heads * dimensions))
    }
}
