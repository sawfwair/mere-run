import Foundation
import MereRunQwenModel

public enum Clef2Catalog {
    public static let modelID = "text-decide-clef-2"
    public static let repository = "Cloudflare/clef-2"
    public static let revision = "0fe0dd34811ce7402715d7f37ea48ae3147394df"
    public static let q4ModelID = "text-decide-clef-2-4bit"
    public static let q4Repository = "Sawfwair/Clef-2-MLX-4bit"
    public static let q4Revision = "312bb8182df9efa7ced73aee5f56ac8881a34ef6"

    static let required = [
        "config.json", "tiktoken.model", "tokenizer_config.json", "processor_config.json",
        "preprocessor_config.json", "video_preprocessor_config.json", "joint_head_config.json",
        "joint_head.safetensors", "model.safetensors.index.json"
    ]
    public static let hubFallback = HubFallbackConfig(
        repoId: repository, revision: revision,
        patterns: required + ["model-*.safetensors", "LICENSE", "README.md"]
    )

    public static let q4HubFallback = HubFallbackConfig(
        repoId: q4Repository, revision: q4Revision,
        patterns: hubFallback.patterns + ["conversion-manifest.json", "qualification.json"]
    )

    static func hasBackbone(_ index: HFSafetensorsIndex) -> Bool {
        let keys = index.weightMap.keys
        return keys.contains("model.language_model.embed_tokens.weight") && keys.contains("lm_head.weight")
            && keys.contains("model.visual.patch_embed.proj.weight")
            && (0..<128).allSatisfy { keys.contains("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_\($0).weight") }
    }

    static func validate(_ backbone: Q35Config, data: Data) throws {
        if let packing = backbone.quantization {
            struct Config: Decodable {
                struct Policy: Decodable { let scope: String? }
                let quantization: Policy
            }
            let policy = try JSONDecoder().decode(Config.self, from: data).quantization
            guard packing.mode == "affine", packing.bits == 4, packing.groupSize == 32,
                  policy.scope == "clef2_experts_and_ngrams" else {
                throw ClefError.invalidConfiguration("Clef 2 supports affine Q4 group 32 for routed experts and n-grams only.")
            }
        }
        let text = backbone.textConfig
        guard backbone.modelType == "qwen4_moe", text.modelType == "qwen4_moe_text",
              !backbone.tieWordEmbeddings,
              text.hiddenSize == 2048, text.numHiddenLayers == 40,
              text.layerTypes == (1...40).map({ $0.isMultiple(of: 4) ? "full_attention" : "linear_attention" }),
              text.numExperts == 256, text.numExpertsPerTok == 8, text.hyperConnectionCount == 4,
              text.pleLayerIds == [2], text.ngramSize == 3, text.headsPerNgram == 8,
              text.pleEmbeddingDimensions == 2048, text.splitNgramParts == 128,
              text.ngramVocabSizeBase == 10_000_000, text.ngramSeed == 1234,
              text.vocabSize == 248_320, text.eosTokenId == 248_044,
              backbone.imageTokenId == 248_056, backbone.videoTokenId == 248_057,
              backbone.visionConfig?.outHiddenSize == text.hiddenSize else {
            throw ClefError.invalidConfiguration("Clef 2 requires the Qwen4-35B-A3B vision checkpoint.")
        }
    }

    static func processor(root: URL) throws -> ClefProcessorConfiguration {
        struct Identity: Decodable { let processor_class: String }
        struct Settings: Decodable {
            let patch_size: Int
            let temporal_patch_size: Int
            let merge_size: Int
            let image_mean: [Double]
            let image_std: [Double]
            let size: ClefProcessorConfiguration.Size
        }
        let decoder = JSONDecoder()
        let identity = try decoder.decode(Identity.self, from: Data(contentsOf: root.appending(path: "processor_config.json")))
        guard identity.processor_class == "Qwen4VLProcessor" else {
            throw ClefError.invalidConfiguration("Clef 2 requires Qwen4VLProcessor.")
        }
        // The split Qwen4 files omit rescaling and sampling defaults.
        func load(_ file: String, video: Bool) throws -> ClefProcessorConfiguration.Processor {
            let settings = try decoder.decode(Settings.self, from: Data(contentsOf: root.appending(path: file)))
            return .init(
                patch_size: settings.patch_size, temporal_patch_size: settings.temporal_patch_size,
                merge_size: settings.merge_size, image_mean: settings.image_mean, image_std: settings.image_std,
                rescale_factor: 1 / 255.0, size: settings.size,
                fps: video ? 2 : nil, min_frames: video ? 4 : nil, max_frames: video ? 768 : nil
            )
        }
        return try .init(image_processor: load("preprocessor_config.json", video: false),
                         video_processor: load("video_preprocessor_config.json", video: true))
    }
}
