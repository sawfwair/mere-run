import MLX
import MLXNN

struct CohereASRAlignmentHead {
    let ctc: (MLXArray) -> MLXArray
    private let project: Linear
    private let melProject: (MLXArray) -> MLXArray
    private let subframes: MLXArray
    private let blocks: [CohereBoundaryBlock]
    private let classifier: (MLXArray) -> MLXArray

    init(_ weights: CohereWeights, config: CohereASRConfig) throws {
        let settings = config.alignmentHeadConfig
        let width = settings.hiddenSize
        ctc = try weights.conv1D("heads.\(settings.wordTimestampLayer).net.1", config.encoderConfig.hiddenSize, settings.vocabSize)
        let head = weights.child("boundary_head")
        project = try head.linear("enc_proj", config.encoderConfig.hiddenSize, width, bias: true)
        melProject = try head.conv1D("mel_proj", 128, width, kernel: 5)
        subframes = try head.tensor("sub", [8, width])
        blocks = try settings.wordBoundaryDilations.enumerated().map { index, dilation in
            try CohereBoundaryBlock(head.child("blocks.\(index)"), width: width, kernel: settings.kernelSize, dilation: dilation)
        }
        classifier = try head.conv1D("out", width, 2)
    }

    func boundaries(_ frames: MLXArray, mel: MLXArray) -> MLXArray {
        let expanded = (project(frames).expandedDimensions(axis: 2) + subframes).reshaped(1, -1, subframes.dim(1))
        var x = expanded[0..., ..<mel.dim(1), 0...] + melProject(mel)
        for block in blocks { x = block(x) }
        return classifier(x)
    }
}

private struct CohereBoundaryBlock {
    let weight: MLXArray
    let bias: MLXArray
    let convolve: (MLXArray) -> MLXArray
    let pointwise: (MLXArray) -> MLXArray

    init(_ weights: CohereWeights, width: Int, kernel: Int, dilation: Int) throws {
        weight = try weights.tensor("norm.weight", [width])
        bias = try weights.tensor("norm.bias", [width])
        convolve = try weights.conv1D("conv", width, width, kernel: kernel, dilation: dilation)
        pointwise = try weights.conv1D("pw", width, width)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let source = x.asType(.float32)
        let centered = source - mean(source)
        let normalized = (centered * rsqrt(mean(square(centered)) + 1e-5)).asType(x.dtype) * weight + bias
        return x + pointwise(silu(convolve(normalized)))
    }
}
