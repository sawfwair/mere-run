import MLX
import MLXFast

private struct ACEMusicSnake {
    let alpha: MLXArray
    let inverseBeta: MLXArray

    init(_ weights: inout ACEMusicWeights, _ name: String, count: Int, dtype: DType) throws {
        alpha = try weights.take(name + ".alpha", [count], dtype: .float32).asType(dtype)
        inverseBeta = try weights.take(name + ".inverse_beta", [count], dtype: .float32).asType(dtype)
        eval(alpha, inverseBeta)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let frequencyWise = x.ndim == 4
        #if os(macOS)
        if frequencyWise, Device.defaultDevice().deviceType == .gpu {
            return aceMusicSnake(
                [x, alpha, inverseBeta], template: [("SIZE", x.size), ("CHANNELS", x.dim(-1)), ("BINS", x.dim(-2))],
                grid: (x.size, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [x.shape], outputDTypes: [x.dtype]
            )[0]
        }
        #endif
        let a = frequencyWise ? alpha.expandedDimensions(axis: -1) : alpha
        let b = frequencyWise ? inverseBeta.expandedDimensions(axis: -1) : inverseBeta
        return x + b * square(sin(x * a))
    }
}

struct ACEMusicDecoderBottleneck {
    private let inputActivation: ACEMusicSnake
    private let hiddenActivation: ACEMusicSnake
    private let first: ACEMusicLinear
    private let second: ACEMusicLinear
    private let shortcut: ACEMusicLinear

    init(weights: inout ACEMusicWeights, width: Int, dtype: DType) throws {
        let latent = ACEMusicDecoder.latentChannels
        let expanded = 64 * width
        let name = "bottleneck_block"
        inputActivation = try ACEMusicSnake(&weights, name + ".act", count: latent, dtype: dtype)
        hiddenActivation = try ACEMusicSnake(&weights, name + ".act2", count: expanded, dtype: dtype)
        first = try ACEMusicLinear(&weights, name + ".conv1", input: latent, output: expanded, dtype: .float32, computeDType: dtype)
        second = try ACEMusicLinear(&weights, name + ".conv2", input: expanded, output: expanded, dtype: .float32, computeDType: dtype)
        shortcut = try ACEMusicLinear(&weights, name + ".shortcut", input: latent, output: expanded, dtype: .float32, computeDType: dtype)
    }

    func callAsFunction(_ input: MLXArray) -> MLXArray {
        second(hiddenActivation(first(inputActivation(input)))) + shortcut(input)
    }
}

struct ACEMusicDecoderBlock {
    struct Spec {
        let input: Int
        let output: Int
        let bins: Int
        let timeStride: Int
        let frequencyStride: Int

        init(_ input: Int, _ output: Int, _ bins: Int, _ timeStride: Int, _ frequencyStride: Int) {
            self.input = input
            self.output = output
            self.bins = bins
            self.timeStride = timeStride
            self.frequencyStride = frequencyStride
        }
    }

    private let spec: Spec
    private let activation: ACEMusicSnake
    private let projection: ACEMusicLinear
    private let convWeight: MLXArray
    private let convBias: MLXArray
    private let transposeWeight: MLXArray
    private let transposeBias: MLXArray
    private let timePadding: Int
    private let frequencyPadding: Int

    init(_ weights: inout ACEMusicWeights, _ name: String, spec: Spec, width: Int, dtype: DType) throws {
        self.spec = spec
        let input = width * spec.input
        let output = width * spec.output
        let timeTaps = max(3, 2 * spec.timeStride)
        let frequencyTaps = max(3, 2 * spec.frequencyStride)
        timePadding = (timeTaps - spec.timeStride) / 2
        frequencyPadding = (frequencyTaps - spec.frequencyStride) / 2
        activation = try ACEMusicSnake(&weights, name + ".act", count: spec.bins, dtype: dtype)
        projection = try ACEMusicLinear(&weights, name + ".projection", input: input, output: output, dtype: .float32, computeDType: dtype)
        convWeight = try weights.take(name + ".conv1.weight", [output, 3, 3, input], dtype: .float32).asType(dtype)
        convBias = try weights.take(name + ".conv1.bias", [output], dtype: .float32).asType(dtype)
        transposeWeight = try weights.take(
            name + ".transposed_conv.weight", [output, timeTaps, frequencyTaps, output], dtype: .float32
        ).asType(dtype)
        transposeBias = try weights.take(name + ".transposed_conv.bias", [output], dtype: .float32).asType(dtype)
        eval(convWeight, convBias, transposeWeight, transposeBias)
    }

    func callAsFunction(_ input: MLXArray) -> MLXArray {
        let projected = projection(input) + transposeBias
        let shortcut = repeated(repeated(projected, count: spec.timeStride, axis: 1), count: spec.frequencyStride, axis: 2)
        let hidden = activation(conv2d(activation(input), convWeight, padding: 1) + convBias)
        eval(shortcut, hidden)
        let output = convTransposed2d(
            hidden, transposeWeight, stride: [spec.timeStride, spec.frequencyStride],
            padding: [timePadding, frequencyPadding]
        ) + shortcut
        eval(output)
        return output
    }
}

#if os(macOS)
private let aceMusicSnake = MLXFast.metalKernel(
    name: "ace_music_snake",
    inputNames: ["features", "alpha", "inverse_beta"], outputNames: ["output"],
    source: """
        uint index = thread_position_in_grid.x;
        if (index >= SIZE) return;
        uint bin = (index / CHANNELS) % BINS;
        float x = features[index];
        float wave = sin(x * float(alpha[bin]));
        output[index] = fma(float(inverse_beta[bin]) * wave, wave, x);
        """
)
#endif
