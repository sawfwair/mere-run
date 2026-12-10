import Foundation
import MLX
import MLXNN

enum Ideogram46Weights {
    enum LoadError: LocalizedError {
        case incompleteAttention(String)
        case unexpectedTextWeight(String)
        case invalidMLX8BitMetadata
        case invalidMLX8BitProjection(String)

        var errorDescription: String? {
            switch self {
            case .incompleteAttention(let layer):
                return "Missing Ideogram 4.6 Dev Q, K, or V projection in \(layer)."
            case .unexpectedTextWeight(let key):
                return "Unexpected Ideogram 4.6 Dev text encoder tensor \(key)."
            case .invalidMLX8BitMetadata:
                return "Expected an Ideogram 4.6 Dev MLX affine 8-bit transformer with group size 64."
            case .invalidMLX8BitProjection(let key):
                return "Invalid packed Ideogram 4.6 Dev transformer projection \(key)."
            }
        }
    }

    private struct TextConfig: Decodable {
        let textConfig: Ideogram4TextEncoderConfiguration

        private enum CodingKeys: String, CodingKey {
            case textConfig = "text_config"
        }
    }

    static func transformer(resources: Ideogram46Resources) throws -> Ideogram4Transformer {
        let config = Ideogram4TransformerConfiguration(
            adalnDim: 512, attentionHeadDim: 256, inChannels: 128, intermediateSize: 12_288,
            llmFeaturesDim: 4_096 * Ideogram4TextFeatures.qwen3VLActivationLayers.count,
            mropeSection: [24, 20, 20], normEps: 1e-5, numAttentionHeads: 18, numLayers: 34, ropeTheta: 5_000_000
        )
        let model = Ideogram4Transformer(
            configuration: config, fusedKernelsEnabled: Ideogram4FusedKernelPolicy.enabled, referenceChannels: 512
        )
        if resources.mlx8Bit {
            let url = resources.root.appending(path: Ideogram46Resources.mlx8BitTransformer)
            let (arrays, metadata) = try MLX.loadArraysAndMetadata(url: url)
            try loadMLX8BitProjections(into: model, arrays: arrays, metadata: metadata)
        } else {
            let arrays = try HFSafetensorsWeightsLoader.loadShardedArrays(
                indexURL: resources.root.appending(path: Ideogram46Resources.transformerIndex)
            )
            try model.update(parameters: ModuleParameters.unflattened(fuseAttention(arrays)), verify: .all)
        }
        eval(model)
        return model
    }

    static func loadMLX8BitProjections(
        into model: Ideogram4Transformer, arrays: [String: MLXArray], metadata: [String: String]
    ) throws {
        let projectionNames = ["attention.qkv", "attention.o", "feed_forward.w1", "feed_forward.w2", "feed_forward.w3"]
        let paths = (0..<model.configuration.numLayers).flatMap { layer in
            projectionNames.map { "layers.\(layer).\($0)" }
        }
        guard Ideogram46Resources.matchesMLX8BitMetadata(metadata),
              metadata["quantized_projections"] == String(paths.count) else {
            throw LoadError.invalidMLX8BitMetadata
        }

        let groupSize = Ideogram46Resources.mlx8BitGroupSize
        let modules = Dictionary(uniqueKeysWithValues: model.leafModules().flattened())
        let replacements = try paths.map { path -> (String, Module) in
            guard let linear = modules[path] as? Linear, linear.bias == nil,
                  let weight = arrays[path + ".weight"], weight.dtype == .uint32,
                  let scales = arrays[path + ".scales"], scales.dtype == .bfloat16,
                  let biases = arrays[path + ".biases"], biases.dtype == .bfloat16,
                  weight.shape == [linear.weight.dim(0), linear.weight.dim(1) / 4],
                  scales.shape == [linear.weight.dim(0), linear.weight.dim(1) / groupSize],
                  biases.shape == scales.shape else {
                throw LoadError.invalidMLX8BitProjection(path)
            }
            return (path, QuantizedLinear(
                weight: weight, scales: scales, biases: biases, groupSize: groupSize, bits: 8, mode: .affine
            ))
        }
        model.update(modules: ModuleChildren.unflattened(replacements))
        try model.update(parameters: ModuleParameters.unflattened(arrays), verify: .all)
    }

    static func fuseAttention(_ arrays: [String: MLXArray]) throws -> [String: MLXArray] {
        let qSuffix = ".to_q.weight"
        var mapped = arrays
        for key in arrays.keys where key.hasSuffix(qSuffix) && key.contains(".attention.") {
            let prefix = String(key.dropLast(qSuffix.count))
            guard let q = mapped.removeValue(forKey: key),
                  let k = mapped.removeValue(forKey: prefix + ".to_k.weight"),
                  let v = mapped.removeValue(forKey: prefix + ".to_v.weight") else {
                throw LoadError.incompleteAttention(prefix)
            }
            mapped[prefix + ".qkv.weight"] = MLX.concatenated([q, k, v], axis: 0)
        }
        let outputSuffix = ".attention.to_out.0.weight"
        for (key, value) in arrays where key.hasSuffix(outputSuffix) {
            mapped.removeValue(forKey: key)
            mapped[String(key.dropLast(outputSuffix.count)) + ".attention.o.weight"] = value
        }
        return mapped.mapValues { $0.asType(.bfloat16) }
    }

    static func textEncoder(resources: Ideogram46Resources) throws -> QwenEncoder {
        let directory = resources.root.appending(path: "text_encoder")
        let config = try JSONDecoder().decode(TextConfig.self, from: Data(contentsOf: directory.appending(path: "config.json")))
        let encoder = QwenEncoder(configuration: config.textConfig.qwenConfiguration)
        var weights: [String: MLXArray] = [:]
        for (key, value) in try MLX.loadArrays(url: directory.appending(path: "model.safetensors")) {
            let name = key.hasPrefix("model.") ? String(key.dropFirst("model.".count)) : key
            if name.hasPrefix("visual.") || name == "lm_head.weight" { continue }
            let prefix = "language_model."
            guard name.hasPrefix(prefix) else { throw LoadError.unexpectedTextWeight(key) }
            weights[String(name.dropFirst(prefix.count))] = value.asType(.bfloat16)
        }
        try encoder.update(parameters: ModuleParameters.unflattened(weights), verify: .all)
        eval(encoder)
        return encoder
    }

    static func vae(resources: Ideogram46Resources) throws -> AutoencoderKL {
        let config = VAEConfig(
            latentChannels: 32, scalingFactor: 1, shiftFactor: 0, blockOutChannels: [128, 256, 512, 512],
            useQuantConv: true, usePostQuantConv: true, attentionNormEps: 1e-6
        )
        let vae = AutoencoderKL(configuration: config, attentionQueryChunkSize: 1_024)
        let url = resources.root.appending(path: "vae/diffusion_pytorch_model.safetensors")
        let expected = Dictionary(uniqueKeysWithValues: vae.parameters().flattened().map { ($0.0, $0.1.ndim) })
        let weights = try MLX.loadArrays(url: url).compactMap { key, value -> (String, MLXArray)? in
            if key.hasPrefix("bn.") { return nil }
            let tensor: MLXArray
            if value.ndim == 4, expected[key] == 2 {
                tensor = value.reshaped(value.dim(0), value.dim(1))
            } else if value.ndim == 4 {
                tensor = value.transposed(0, 2, 3, 1)
            } else {
                tensor = value
            }
            return (key, tensor.asType(.bfloat16))
        }
        try vae.update(parameters: ModuleParameters.unflattened(weights), verify: .all)
        eval(vae)
        return vae
    }
}
