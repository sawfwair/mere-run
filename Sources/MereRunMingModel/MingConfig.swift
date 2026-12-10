#if os(macOS)
// Adapted from ming-image-swift (MIT), Copyright (c) 2026 Xocialize.
// Component configs, decoded from the checkpoint's own config.json files (the resolved values are
// the oracle truths — never hard-code a default that a config file carries).
import Foundation

public struct MingLLMConfig: Codable, Sendable {
    public var hiddenSize: Int
    public var numHiddenLayers: Int
    public var numAttentionHeads: Int
    public var numKeyValueHeads: Int
    public var headDim: Int
    public var intermediateSize: Int
    public var moeIntermediateSize: Int
    public var numExperts: Int
    public var numExpertsPerTok: Int
    public var numSharedExperts: Int
    public var firstKDenseReplace: Int
    public var nGroup: Int
    public var topkGroup: Int
    public var routedScalingFactor: Float
    public var normTopkProb: Bool
    public var rmsNormEps: Float
    public var ropeTheta: Double
    public var partialRotaryFactor: Float
    public var vocabSize: Int
    public var imagePatchToken: Int
    public var imageStartToken: Int
    public var imageEndToken: Int
    public var spatialMergeSize: Int
    public var routerType: String
    public var useQkvBias: Bool
    public var useBias: Bool

    enum CodingKeys: String, CodingKey {
        case hiddenSize = "hidden_size", numHiddenLayers = "num_hidden_layers"
        case numAttentionHeads = "num_attention_heads", numKeyValueHeads = "num_key_value_heads"
        case headDim = "head_dim", intermediateSize = "intermediate_size"
        case moeIntermediateSize = "moe_intermediate_size", numExperts = "num_experts"
        case numExpertsPerTok = "num_experts_per_tok", numSharedExperts = "num_shared_experts"
        case firstKDenseReplace = "first_k_dense_replace", nGroup = "n_group", topkGroup = "topk_group"
        case routedScalingFactor = "routed_scaling_factor", normTopkProb = "norm_topk_prob"
        case rmsNormEps = "rms_norm_eps", ropeTheta = "rope_theta", partialRotaryFactor = "partial_rotary_factor"
        case vocabSize = "vocab_size", imagePatchToken = "image_patch_token"
        case imageStartToken = "image_start_token", imageEndToken = "image_end_token"
        case spatialMergeSize = "spatial_merge_size", routerType = "router_type"
        case useQkvBias = "use_qkv_bias", useBias = "use_bias"
    }

    public var rotaryDim: Int { Int(Float(headDim) * partialRotaryFactor) }
}

public struct MingVisionConfig: Codable, Sendable {
    public var depth: Int
    public var hiddenSize: Int
    public var intermediateSize: Int
    public var numHeads: Int
    public var outHiddenSize: Int
    public var patchSize: Int
    public var spatialMergeSize: Int
    public var temporalPatchSize: Int
    public var windowSize: Int
    public var fullattBlockIndexes: [Int]
    public var inChannels: Int

    enum CodingKeys: String, CodingKey {
        case depth, hiddenSize = "hidden_size", intermediateSize = "intermediate_size", numHeads = "num_heads"
        case outHiddenSize = "out_hidden_size", patchSize = "patch_size", spatialMergeSize = "spatial_merge_size"
        case temporalPatchSize = "temporal_patch_size", windowSize = "window_size"
        case fullattBlockIndexes = "fullatt_block_indexes", inChannels = "in_channels"
    }
}

public struct MingMLLMConfig: Codable, Sendable {
    public var llmConfig: MingLLMConfig
    public var visionConfig: MingVisionConfig
    public var mlpDepth: Int
    enum CodingKeys: String, CodingKey {
        case llmConfig = "llm_config", visionConfig = "vision_config", mlpDepth = "mlp_depth"
    }
}

/// connector/config.json — a Qwen2 (1.5B shape), run non-causally as an encoder.
public struct MingConnectorConfig: Codable, Sendable {
    public var hiddenSize: Int
    public var intermediateSize: Int
    public var numHiddenLayers: Int
    public var numAttentionHeads: Int
    public var numKeyValueHeads: Int
    public var rmsNormEps: Float
    public var ropeTheta: Double
    public var vocabSize: Int
    enum CodingKeys: String, CodingKey {
        case hiddenSize = "hidden_size", intermediateSize = "intermediate_size"
        case numHiddenLayers = "num_hidden_layers", numAttentionHeads = "num_attention_heads"
        case numKeyValueHeads = "num_key_value_heads", rmsNormEps = "rms_norm_eps", ropeTheta = "rope_theta"
        case vocabSize = "vocab_size"
    }
    public var headDim: Int { hiddenSize / numAttentionHeads }
}

/// mlp/config.json — the glue between the MLLM and the DiT.
public struct MingGlueConfig: Codable, Sendable {
    public var useIdentityMlp: Bool
    public var useVlmDirectvlmCondition: Bool
    public var useLearnableTokenCondition: Bool
    public var diffusionCInputDim: Int
    public var textEncoderNorm: Bool
    public var connectorNorm: Bool
    public var imgGenScales: [Int]
    public var selectedHiddenStatesLayers: [Int]
    public var diffusionInnerDim: Int
    enum CodingKeys: String, CodingKey {
        case useIdentityMlp = "use_identity_mlp", useVlmDirectvlmCondition = "use_vlm_directvlm_condition"
        case useLearnableTokenCondition = "use_learnable_token_condition", diffusionCInputDim = "diffusion_c_input_dim"
        case textEncoderNorm = "text_encoder_norm", connectorNorm = "connector_norm", imgGenScales = "img_gen_scales"
        case selectedHiddenStatesLayers = "selected_hidden_states_layers", diffusionInnerDim = "diffusion_inner_dim"
    }
}

/// transformer/config.json — the Z-Image S3-DiT shape + Ming's capability fields.
public struct MingDiTConfig: Codable, Sendable {
    public var allPatchSize: [Int]
    public var allFPatchSize: [Int]
    public var axesDims: [Int]
    public var axesLens: [Int]
    public var capFeatDim: Int
    public var dim: Int
    public var inChannels: Int
    public var nHeads: Int
    public var nKVHeads: Int
    public var nLayers: Int
    public var nRefinerLayers: Int
    public var normEps: Float
    public var qkNorm: Bool
    public var ropeTheta: Double
    public var tScale: Float
    public var alignmentPaddingMode: String       // "zero_masked" (Design) | "learned" (Layer)
    public var multiFrameOutput: Bool
    enum CodingKeys: String, CodingKey {
        case allPatchSize = "all_patch_size", allFPatchSize = "all_f_patch_size", axesDims = "axes_dims"
        case axesLens = "axes_lens", capFeatDim = "cap_feat_dim", dim, inChannels = "in_channels"
        case nHeads = "n_heads", nKVHeads = "n_kv_heads", nLayers = "n_layers", nRefinerLayers = "n_refiner_layers"
        case normEps = "norm_eps", qkNorm = "qk_norm", ropeTheta = "rope_theta", tScale = "t_scale"
        case alignmentPaddingMode = "alignment_padding_mode", multiFrameOutput = "multi_frame_output"
    }
    public var learnedPadding: Bool { alignmentPaddingMode == "learned" }
}

/// vae/config.json — AutoencoderKLQwenImage (Wan-2.1-style causal 3-D VAE) widened to RGBA.
public struct MingVAEConfig: Codable, Sendable {
    public var baseDim: Int
    public var dimMult: [Int]
    public var numResBlocks: Int
    public var zDim: Int
    public var inputChannels: Int
    public var scalingFactor: Float
    public var shiftFactor: Float
    public var temperalDownsample: [Bool]
    public var attnScales: [Float]
    enum CodingKeys: String, CodingKey {
        case baseDim = "base_dim", dimMult = "dim_mult", numResBlocks = "num_res_blocks", zDim = "z_dim"
        case inputChannels = "input_channels", scalingFactor = "scaling_factor", shiftFactor = "shift_factor"
        case temperalDownsample = "temperal_downsample", attnScales = "attn_scales"
    }
}

public enum MingConfigs {
    public static func load<T: Decodable>(_ type: T.Type, _ url: URL) throws -> T {
        try JSONDecoder().decode(T.self, from: Data(contentsOf: url))
    }
}

#endif
