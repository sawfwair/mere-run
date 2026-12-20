import Foundation
import MereRunCore
@preconcurrency import MLX
import MLXNN

/// Spatial DINOv2-L/14 with four registers and FLiTo's learned RGBA branch.
/// Each selected block contributes all its unnormalized tokens, including CLS.
struct FLiToConditioner {
    static let backbone = DINOv2Configuration(
        hiddenSize: 1_024, layerCount: 24, headCount: 16, intermediateSize: 4_096,
        patchSize: 14, positionGridSize: 37, positionInterpolationOffset: 0
    )

    let dino: FLiToWeights
    let patch: FLiToWeights

    #if os(macOS)
    // Apple MLX uses precise pow(x, 2) in the spatial DINO layer norm.
    // Fast pow and x*x both change rounding at the FP16 sampler boundary.
    private static let centeredSquare = MLXFast.metalKernel(
        name: "flito_spatial_dino_centered_square",
        inputNames: ["values"], outputNames: ["squares"],
        source: """
        uint i = thread_position_in_grid.x;
        squares[i] = metal::precise::pow(float(values[i]), 2.0f);
        """
    )
    #endif

    static func spatialNorm(_ features: MLXArray) -> MLXArray {
        let centered = features - MLX.mean(features, axis: -1, keepDims: true)
        let squares: MLXArray
        #if os(macOS)
        if Device.defaultDevice().deviceType == .gpu {
            squares = centeredSquare(
                [centered], grid: (centered.size, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [centered.shape], outputDTypes: [.float32]
            )[0]
        } else {
            squares = centered ** 2
        }
        #else
        squares = centered ** 2
        #endif
        let variance = MLX.mean(squares, axis: -1, keepDims: true)
        return centered * rsqrt(variance + 1e-5)
    }

    func encode(
        premultipliedRGBA rgba: MLXArray,
        configuration config: DINOv2Configuration = Self.backbone,
        selected: Set<Int> = [4, 11, 17, 23]
    ) throws -> MLXArray {
        let size = config.positionGridSize * config.patchSize
        guard rgba.shape == [1, size, size, 4] else {
            throw FLiToError.invalidInput("Expected one \(size) × \(size) RGBA image.")
        }
        let width = config.hiddenSize
        let count = config.positionGridSize * config.positionGridSize
        let mean = MLXArray([Float(0.485), 0.456, 0.406])
        let std = MLXArray([Float(0.229), 0.224, 0.225])
        let rgb = (rgba[0..., 0..., 0..., 0..<3] - mean) / std

        func embed(_ input: MLXArray, _ weights: FLiToWeights, _ name: String) throws -> MLXArray {
            let kernel = try weights.tensor("\(name).weight", [width, input.dim(-1), config.patchSize, config.patchSize])
            let patches = MLX.conv2d(input, kernel.transposed(0, 2, 3, 1), stride: IntOrPair(config.patchSize))
            return try patches.reshaped(1, count, width) + weights.tensor("\(name).bias", [width])
        }

        let patches = try embed(rgb, dino, "embeddings.patch_embeddings.projection")
        let position = try dino.tensor("embeddings.position_embeddings", [1, count + 1, width])
        let cls = try dino.tensor("embeddings.cls_token", [1, 1, width]) + position[0..., 0..<1]
        let registers = try dino.tensor("embeddings.register_tokens", [1, 4, width])
        var tokens = MLX.concatenated([cls, registers, patches + position[0..., 1...]], axis: 1)
        var features = [MLXArray]()
        for index in 0..<config.layerCount {
            try Task.checkCancellation()
            let block = try dinoBlock(index, config: config)
            tokens = block(tokens)
            if selected.contains(index) { features.append(tokens) }
            if index.isMultiple(of: 4) { MLX.eval(tokens) }
        }
        let spatial = Self.spatialNorm(MLX.concatenated(features, axis: -1))
        let learnedInput = MLX.concatenated([rgb, rgba[0..., 0..., 0..., 3...]], axis: -1)
        let learned = try embed(learnedInput, patch, "learnable_model")
        let padding = try patch.tensor("learnable_paddings", [5, width]).reshaped(1, 5, width)
        let extra = MLX.concatenated([padding, learned], axis: 1)
        let conditioning = MLX.concatenated([spatial, extra], axis: -1).squeezed(axis: 0)
        MLX.eval(conditioning)
        return conditioning
    }

    /// Join the separate Hugging Face Q/K/V projections for the shared
    /// DINOv2 block. Its LayerScale and exact GELU match the register model.
    private func dinoBlock(_ index: Int, config: DINOv2Configuration) throws -> DINOv2Block {
        let root = "encoder.layer.\(index)"
        let d = config.hiddenSize
        let h = config.intermediateSize
        var parameters: [String: MLXArray] = [:]
        for (source, target, output, input) in [
            ("norm1", "norm1", d, 0), ("norm2", "norm2", d, 0),
            ("attention.output.dense", "attn.proj", d, d),
            ("mlp.fc1", "mlp.fc1", h, d), ("mlp.fc2", "mlp.fc2", d, h),
        ] {
            parameters["\(target).weight"] = try dino.tensor(
                "\(root).\(source).weight", input == 0 ? [output] : [output, input]
            )
            parameters["\(target).bias"] = try dino.tensor("\(root).\(source).bias", [output])
        }
        // Both Hugging Face LayerScale modules name their parameter lambda1.
        for n in 1...2 {
            parameters["ls\(n).gamma"] = try dino.tensor("\(root).layer_scale\(n).lambda1", [d])
        }
        for (suffix, shape) in [("weight", [d, d]), ("bias", [d])] {
            let qkv = try ["query", "key", "value"].map {
                try dino.tensor("\(root).attention.attention.\($0).\(suffix)", shape)
            }
            parameters["attn.qkv.\(suffix)"] = MLX.concatenated(qkv, axis: 0)
        }
        let block = DINOv2Block(configuration: config)
        try block.update(parameters: ModuleParameters.unflattened(parameters), verify: .all)
        return block
    }
}
