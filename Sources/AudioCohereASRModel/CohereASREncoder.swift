import MLX
import MLXNN

struct CohereASREncoder {
    private let subsample: [(MLXArray) -> MLXArray]
    private let project: Linear
    private let layers: [CohereEncoderLayer]
    private let finalNorm: (MLXArray) -> MLXArray

    init(_ weights: CohereWeights, _ config: CohereASRConfig.Stack) throws {
        let channels = 256
        let convolutions = weights.child("pre_encode.conv")
        subsample = try [
            (0, 1, 3, 2, 1), (2, channels, 3, 2, channels), (3, channels, 1, 1, 1),
            (5, channels, 3, 2, channels), (6, channels, 1, 1, 1)
        ].map { index, input, kernel, stride, groups in
            let layer = convolutions.child(String(index))
            let weight = try layer.tensor("weight", [channels, input / groups, kernel, kernel]).transposed(0, 2, 3, 1)
            let bias = try layer.tensor("bias", [channels])
            return { conv2d($0, weight, stride: .init(stride), padding: .init(kernel / 2), groups: groups) + bias }
        }
        project = try weights.linear("pre_encode.out", channels * 16, config.hiddenSize, bias: true)
        layers = try (0..<config.numHiddenLayers).map { try CohereEncoderLayer(weights.child("layers.\($0)"), config) }
        finalNorm = try weights.norm("final_norm", config.hiddenSize, config.rmsNormEps)
    }

    func callAsFunction(_ mel: MLXArray, capture: Set<Int>) throws -> (MLXArray, [Int: MLXArray]) {
        var x = mel.expandedDimensions(axis: -1)
        x = silu(subsample[0](x))
        x = silu(subsample[2](subsample[1](x)))
        x = silu(subsample[4](subsample[3](x)))
        // The checkpoint flattens channels before frequency.
        x = project(x.transposed(0, 1, 3, 2).reshaped(1, x.dim(1), -1))
        var states: [Int: MLXArray] = [:]
        for (index, layer) in layers.enumerated() {
            try Task.checkCancellation()
            x = layer(x)
            // Bound the lazy graph across the 48-layer encoder.
            eval(x)
            if capture.contains(index) { states[index] = x }
        }
        return (finalNorm(x), states)
    }
}

private struct CohereEncoderConvolution {
    let input: (MLXArray) -> MLXArray
    let depthwise: (MLXArray) -> MLXArray
    let output: (MLXArray) -> MLXArray
    let scale: MLXArray
    let shift: MLXArray
    let width: Int

    init(_ weights: CohereWeights, width: Int) throws {
        self.width = width
        input = try weights.conv1D("pointwise_conv1", width, width * 2)
        depthwise = try weights.conv1D("depthwise_conv", width, width, kernel: 9, groups: width)
        output = try weights.conv1D("pointwise_conv2", width, width)
        let norm = weights.child("batch_norm")
        let variance = try norm.tensor("running_var", [width]).asType(.float32)
        let mean = try norm.tensor("running_mean", [width]).asType(.float32)
        scale = try norm.tensor("weight", [width]).asType(.float32) * rsqrt(variance + 1e-5)
        shift = try norm.tensor("bias", [width]).asType(.float32) - mean * scale
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let gates = input(x)
        let activated = gates[.ellipsis, ..<width] * sigmoid(gates[.ellipsis, width...])
        let convolved = depthwise(activated).asType(.float32)
        return output(silu((convolved * scale + shift).asType(x.dtype)))
    }
}

private struct CohereEncoderLayer {
    let first: CohereFeedForward
    let last: CohereFeedForward
    let attention: CohereAttention
    let convolution: CohereEncoderConvolution
    let preFirst: (MLXArray) -> MLXArray
    let preAttention: (MLXArray) -> MLXArray
    let preConv: (MLXArray) -> MLXArray
    let preLast: (MLXArray) -> MLXArray

    init(_ weights: CohereWeights, _ config: CohereASRConfig.Stack) throws {
        first = try CohereFeedForward(weights.child("feed_forward1"), config, bias: true)
        last = try CohereFeedForward(weights.child("feed_forward2"), config, bias: true)
        attention = try CohereAttention(weights.child("self_attn"), config, layout: .encoder)
        convolution = try CohereEncoderConvolution(weights.child("conv"), width: config.hiddenSize)
        preFirst = try weights.norm("norm_feed_forward1", config.hiddenSize, config.rmsNormEps)
        preAttention = try weights.norm("norm_self_att", config.hiddenSize, config.rmsNormEps)
        preConv = try weights.norm("norm_conv", config.hiddenSize, config.rmsNormEps)
        preLast = try weights.norm("norm_feed_forward2", config.hiddenSize, config.rmsNormEps)
    }

    func callAsFunction(_ input: MLXArray) -> MLXArray {
        let firstResidual = input + 0.5 * first(preFirst(input))
        let normalized = preAttention(firstResidual)
        let attended = firstResidual + attention.attend(attention.query(normalized, position: 0),
                                                        attention.keyValue(normalized, position: 0))
        let convolved = attended + convolution(preConv(attended))
        return convolved + 0.5 * last(preLast(convolved))
    }
}
