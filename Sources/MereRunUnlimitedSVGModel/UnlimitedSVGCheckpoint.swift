import Foundation
import MereRunUnlimitedOCRModel
import MLX

package enum UnlimitedSVGCheckpoint {
    package static let imageSize = 2048
    package static let grid = imageSize / 64
    // Each row has a learned newline, and a learned view separator follows the grid.
    package static let visualTokens = grid * (grid + 1) + 1
    package static let context = 32_768
    package static let bos = 0
    package static let eos = 1
    package static let imageToken = 128_815

    private struct Configuration: Decodable {
        let architectures: [String]
        let modelType: String
        let hiddenSize: Int
        let intermediateSize: Int
        let moeIntermediateSize: Int
        let maxPositionEmbeddings: Int
        let numHiddenLayers: Int
        let numAttentionHeads: Int
        let numKeyValueHeads: Int
        let vocabSize: Int
        let firstKDenseReplace: Int
        let nRoutedExperts: Int
        let nSharedExperts: Int
        let numExpertsPerTok: Int
        let topkMethod: String
        let bosTokenId: Int
        let eosTokenId: Int
        let useMla: Bool
        let ropeTheta: Float?
        let rmsNormEps: Float?
        let normTopkProb: Bool?
        let routedScalingFactor: Float?
    }

    private struct Index: Decodable {
        let weightMap: [String: String]
    }

    package static func load(from root: URL, shard: String) throws -> [String: MLXArray] {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let config = try decoder.decode(Configuration.self, from: Data(contentsOf: root.appendingPathComponent("config.json")))
        guard config.architectures.contains("UnlimitedSVGForCausalLM"), config.modelType == "deepseek_vl_v2",
              config.hiddenSize == 1280, config.intermediateSize == 6848, config.moeIntermediateSize == 896,
              config.maxPositionEmbeddings == context, config.vocabSize == 129280, config.numHiddenLayers == 12,
              config.numAttentionHeads == 10, config.numKeyValueHeads == 10, !config.useMla,
              config.firstKDenseReplace == 1, config.nRoutedExperts == 64, config.nSharedExperts == 2,
              config.numExpertsPerTok == 6, config.topkMethod == "greedy", config.bosTokenId == bos, config.eosTokenId == eos,
              config.ropeTheta ?? 10000 == 10000, config.rmsNormEps ?? 1e-6 == 1e-6,
              config.normTopkProb != true, config.routedScalingFactor ?? 1 == 1 else {
            throw UnlimitedSVGModelError.configuration
        }

        // The checkpoint shares SAM, CLIP, the projector and DeepSeek MoE with OCR.
        // Its decoder uses causal attention, and CLIP generates position IDs at runtime.
        let expected = UnlimitedOCRCheckpoint.shapes.filter {
            !$0.key.contains(".dash_router.") && !$0.key.contains(".indexer.") && !$0.key.hasSuffix(".position_ids")
        }
        let index = try decoder.decode(Index.self, from: Data(contentsOf: root.appendingPathComponent("model.safetensors.index.json")))
        guard Set(index.weightMap.values) == [shard], Set(index.weightMap.keys) == Set(expected.keys) else {
            throw UnlimitedSVGModelError.checkpoint("unexpected tensors or shard in the index")
        }
        let tensors = try MLX.loadArrays(url: root.appendingPathComponent(shard))
        guard Set(tensors.keys) == Set(expected.keys) else {
            throw UnlimitedSVGModelError.checkpoint("tensor names do not match the index")
        }
        for (name, shape) in expected {
            guard let tensor = tensors[name], tensor.shape == shape, tensor.dtype == .bfloat16 else {
                throw UnlimitedSVGModelError.checkpoint("expected BF16 tensor \(name) with shape \(shape)")
            }
        }
        return tensors
    }
}

package enum UnlimitedSVGModelError: LocalizedError {
    case configuration
    case checkpoint(String)

    package var errorDescription: String? {
        switch self {
        case .configuration: "Unsupported Unlimited-SVG checkpoint configuration."
        case .checkpoint(let detail): "Invalid Unlimited-SVG checkpoint: \(detail)."
        }
    }
}
