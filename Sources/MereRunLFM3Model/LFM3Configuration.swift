import Foundation

package struct LFM3Error: LocalizedError {
    package let message: String
    package init(_ message: String) { self.message = message }
    package var errorDescription: String? { "LFM3: \(message)" }
}

/// These are the two QAD releases. The draft GGUF stores the number of
/// layers completed at each tap, whereas the native config uses layer IDs.
package enum LFM3Variant: String, CaseIterable, Sendable {
    case text = "LFM3-1.7B"
    case vision = "LFM3-VL-2B"

    package var contextLength: Int { self == .vision ? 128_000 : 262_144 }
    package var targetFile: String { "\(rawValue)-QAD-Q4_0.gguf" }
    package var draftFile: String { "\(rawValue)-DFlash2-Q4_0.gguf" }
    package static let projectorFile = "mmproj-LFM3-VL-2B-F16.gguf"
    package static let blockSize = 16
    package static let layerIDs = [2, 6, 10, 18, 22]
    package static let vocabulary = 128_000
    package static let pad = 124_893
    package static let bos = 124_894
    package static let eos = 124_900
    package static let image = 125_030
    // The drafts declare 128k RoPE positions but were trained to 32k.
    package static let draftContext = 32_768

    enum Layer: String, Decodable {
        case conv
        case full = "full_attention"
        case sliding = "sliding_attention"
    }

    static let layers: [Layer] = (0..<24).map {
        if $0 == 0 || $0 % 2 == 1 { return .conv }
        return $0 % 4 == 0 ? .sliding : .full
    }

    package static func read(from url: URL) throws -> Self {
        let config = try JSONDecoder().decode(Configuration.self, from: Data(contentsOf: url))
        return config.variant
    }

    /// Validate the bundle without instantiating any tensors or allocating GPU memory.
    package func validateBundle(at root: URL) throws {
        guard try Self.read(from: root.appending(path: "config.json")) == self else {
            throw LFM3Error("configuration belongs to another model")
        }
        _ = try LFM3GGUF(url: root.appending(path: "target/\(targetFile)"), kind: .target, variant: self)
        _ = try LFM3GGUF(url: root.appending(path: "dflash2/\(draftFile)"), kind: .draft, variant: self)
        if self == .vision {
            try LFM3ImageGrid.validateProcessor(at: root.appending(path: "processor_config.json"))
            _ = try LFM3GGUF(url: root.appending(path: "target/\(Self.projectorFile)"), kind: .projector, variant: self)
        }
    }

    private struct Configuration: Decodable {
        let variant: LFM3Variant

        enum CodingKeys: String, CodingKey {
            case type = "model_type", text = "text_config", vision = "vision_config"
            case image = "image_token_id", projector = "projector_hidden_size", factor = "downsample_factor"
            case projectorAct = "projector_hidden_act", projectorBias = "projector_bias"
            case projectorEpsilon = "projector_layer_norm_eps", visionStart = "vision_start_token_id"
            case visionEnd = "vision_end_token_id"
        }

        init(from decoder: Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            let type = try container.decode(String.self, forKey: .type)
            let text: Language
            switch type {
            case "lfm3":
                variant = .text
                text = try Language(from: decoder)
            case "lfm3_vl":
                variant = .vision
                text = try container.decode(Language.self, forKey: .text)
                let vision = try container.decode(Vision.self, forKey: .vision)
                guard try container.decode(Int.self, forKey: .image) == LFM3Variant.image,
                      try container.decode(Int.self, forKey: .visionStart) == 125_009,
                      try container.decode(Int.self, forKey: .visionEnd) == 125_010,
                      try container.decode(String.self, forKey: .projectorAct) == "gelu",
                      try container.decode(Bool.self, forKey: .projectorBias),
                      try container.decode(Float.self, forKey: .projectorEpsilon) == 1e-6,
                      try container.decode(Int.self, forKey: .projector) == 4096,
                      try container.decode(Int.self, forKey: .factor) == 2,
                      vision.matchesRelease else { throw LFM3Error("unsupported vision configuration") }
            default:
                throw LFM3Error("unsupported model type \(type)")
            }
            guard text.matchesRelease, text.maxPositions == variant.contextLength else {
                throw LFM3Error("expected the \(variant.rawValue) language configuration")
            }
        }
    }

    private struct Language: Decodable {
        struct Rotary: Decodable {
            struct Parameters: Decodable {
                let base: Float
                let type: String
                let fraction: Float?
                enum CodingKeys: String, CodingKey { case base = "rope_theta", type = "rope_type", fraction = "partial_rotary_factor" }
            }
            let full: Parameters
            let sliding: Parameters
            enum CodingKeys: String, CodingKey { case full = "full_attention", sliding = "sliding_attention" }
        }
        let hidden, intermediate, heads, kvHeads, headDim, width, window, maxPositions, vocab, count, bos, pad, eos: Int
        let tied, sandwich, convBias: Bool
        let layers: [Layer]
        let rope: Rotary
        let epsilon: Float
        enum CodingKeys: String, CodingKey {
            case hidden = "hidden_size", intermediate = "intermediate_size", heads = "num_attention_heads"
            case kvHeads = "num_key_value_heads", headDim = "head_dim", width = "conv_L_cache"
            case window = "sliding_window", maxPositions = "max_position_embeddings", vocab = "vocab_size"
            case tied = "tie_word_embeddings", sandwich = "use_sandwich_norm", layers = "layer_types"
            case rope = "rope_parameters", epsilon = "norm_eps", count = "num_hidden_layers"
            case pad = "pad_token_id", eos = "eos_token_id", bos = "bos_token_id", convBias = "conv_bias"
        }
        var matchesRelease: Bool {
            hidden == 2048 && intermediate == 7680 && heads == 16 && kvHeads == 4 && headDim == 128
                && width == 7 && window == 256 && vocab == LFM3Variant.vocabulary && tied && sandwich
                && count == 24 && layers == LFM3Variant.layers && epsilon == 1e-5
                && !convBias && bos == LFM3Variant.bos && rope.full.type == "default" && rope.sliding.type == "default"
                && rope.full.base == 1e6 && rope.full.fraction == 0.5 && rope.sliding.base == 1e4
                && (rope.sliding.fraction ?? 1) == 1 && pad == LFM3Variant.pad && eos == LFM3Variant.eos
        }
    }

    private struct Vision: Decodable {
        let hidden, intermediate, heads, kvHeads, patch, temporal, merge, channels, kernel: Int
        let epsilon: Float
        let rope: Language.Rotary.Parameters
        let layers: [Layer]
        enum CodingKeys: String, CodingKey {
            case hidden = "hidden_size", intermediate = "intermediate_size", heads = "num_attention_heads"
            case kvHeads = "num_key_value_heads", patch = "patch_size", temporal = "temporal_patch_size"
            case merge = "spatial_merge_size", layers = "layer_types", channels = "in_channels"
            case kernel = "conv_kernel_size", epsilon = "norm_eps", rope = "rope_parameters"
        }
        var matchesRelease: Bool {
            hidden == 1024 && intermediate == 2560 && heads == 16 && kvHeads == 8
                && channels == 3 && kernel == 3 && epsilon == 1e-5 && rope.base == 1e6 && rope.type == "axial"
                && patch == 16 && temporal == 2 && merge == 2 && layers == Array(LFM3Variant.layers.prefix(14)).map {
                    $0 == .conv ? .conv : .full
                }
        }
    }
}
