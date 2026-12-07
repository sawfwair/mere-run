import Foundation
import MLX
import MLXNN

package struct KandinskyImageSRTransformer {
    private let input: Linear
    private let blocks: [KandinskyImageSRBlock]
    private let output: Linear
    private let outputModulation: Linear
    private let timeTable: MLXArray
    private let rotary: KandinskyImageSRRotary
    private let side: Int
    private let channels: Int
    private let width: Int

    package init(configuration: KandinskyImageSRConfiguration, arrays: [String: MLXArray]) throws {
        try configuration.validate()
        let weights = KandinskyImageSRWeights(arrays: arrays)
        let width = configuration.modelDim
        let steps = configuration.bakedTimesteps.count
        input = try weights.linear("visual_embeddings.in_layer", configuration.inVisualDim * 4, width)
        blocks = try (0..<configuration.numVisualBlocks).map { index in
            try KandinskyImageSRBlock(configuration, weights.prefixed("visual_transformer_blocks.\(index)."))
        }
        output = try weights.linear("out_layer.out_layer", width, configuration.outVisualDim * 4)
        outputModulation = try weights.linear(
            "out_layer.modulation.out_layer", configuration.timeDim, width * 2, dtype: .float32
        )
        timeTable = try weights.tensor("time_embed_table", [steps, configuration.timeDim], .float32)
        side = configuration.bakedLatentSize / 2
        channels = configuration.inVisualDim
        self.width = width
        rotary = KandinskyImageSRRotary(side: side, axes: configuration.axesDims)
    }

    // The VAE uses NCHW, while the transformer embeds patches in row-major order.
    package func predict(_ latent: MLXArray, timestepIndex: Int) -> MLXArray {
        let patches = latent.transposed(0, 2, 3, 1)
            .reshaped(1, side, 2, side, 2, channels)
            .transposed(0, 1, 3, 2, 4, 5)
            .reshaped(1, side * side, 4 * channels)
        var hidden = input(patches.asType(.bfloat16))
        for block in blocks {
            hidden = block(hidden, rotary: rotary, timestepIndex: timestepIndex)
            // Keep the Metal graph bounded to one block per evaluation.
            eval(hidden)
        }

        let time = silu(timeTable[timestepIndex]).asType(.bfloat16)
        let modulation = outputModulation(time).asType(.bfloat16).asType(.float32)
        let normalized = MLXFast.layerNorm(hidden.asType(.float32), eps: 1e-5)
        let modulated = normalized * (1 + modulation[width...]) + modulation[..<width]
        // The output projection lays out channels before the two patch axes.
        return output(modulated.asType(.bfloat16))
            .reshaped(1, side, side, channels, 2, 2)
            .transposed(0, 3, 1, 4, 2, 5)
            .reshaped(1, channels, side * 2, side * 2)
    }
}

struct KandinskyImageSRWeights {
    let arrays: [String: MLXArray]
    private let prefix: String

    init(arrays: [String: MLXArray], prefix: String = "") {
        self.arrays = arrays
        self.prefix = prefix
    }

    func prefixed(_ component: String) -> Self {
        .init(arrays: arrays, prefix: prefix + component)
    }

    func tensor(_ name: String, _ shape: [Int], _ dtype: DType = .bfloat16) throws -> MLXArray {
        let key = prefix + name
        guard let array = arrays[key], array.shape == shape, array.dtype == dtype else {
            throw KandinskyImageSRError.tensor(key)
        }
        return array
    }

    func linear(
        _ name: String, _ input: Int, _ output: Int, bias: Bool = true, dtype: DType = .bfloat16
    ) throws -> Linear {
        let weight = try tensor(name + ".weight", [output, input], dtype)
        let bias = bias ? try tensor(name + ".bias", [output], dtype) : nil
        // The reference autocasts linear projections, including final modulation.
        return Linear(weight: weight.asType(.bfloat16), bias: bias?.asType(.bfloat16))
    }
}

struct KandinskyImageSRRotary {
    let cosine: MLXArray
    let sine: MLXArray

    init(side: Int, axes: [Int]) {
        let pairs = axes.map { $0 / 2 }
        let positions = MLXArray(0..<side).asType(.float32)
        func angles(_ count: Int) -> MLXArray {
            let logFrequencyStep = -Foundation.log(Float(10_000)) / Float(count)
            let frequencies = exp(MLXArray(0..<count).asType(.float32) * logFrequencyStep)
            return positions.expandedDimensions(axis: 1) * frequencies
        }
        let height = broadcast(angles(pairs[1]).expandedDimensions(axis: 1), to: [side, side, pairs[1]])
        let width = broadcast(angles(pairs[2]).expandedDimensions(axis: 0), to: [side, side, pairs[2]])
        let radians = concatenated([MLXArray.zeros([side, side, pairs[0]]), height, width], axis: -1)
            .reshaped(1, 1, side * side, -1)
        cosine = cos(radians)
        sine = sin(radians)
    }

    func apply(_ value: MLXArray) -> MLXArray {
        let paired = value.asType(.float32).reshaped(value.shape.dropLast() + [value.dim(-1) / 2, 2])
        let even = paired[.ellipsis, 0]
        let odd = paired[.ellipsis, 1]
        return stacked([even * cosine - odd * sine, even * sine + odd * cosine], axis: -1)
            .reshaped(value.shape).asType(.bfloat16)
    }
}
