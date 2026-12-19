import AudioDrama3Model
import Foundation
import MereRunQwenModel
import MLX
import MLXNN

struct FishError: LocalizedError {
    let message: String
    init(_ message: String) { self.message = message }
    var errorDescription: String? { "Fish Realtime1-Mini: \(message)" }
}

package enum FishComponent: String, Decodable, Sendable {
    case atd = "fish_atd"
    case thinker = "fish_omni"

    package static func identify(_ root: URL) throws -> Self {
        try FishConfiguration.load(root).component
    }
}

struct FishConfiguration: Decodable {
    struct Encoder: Decodable {
        let d_model, encoder_layers, encoder_attention_heads, encoder_ffn_dim, output_dim: Int
        let downsample_hidden_size, num_mel_bins, n_window, rope_base: Int
        let attention_window_size: [Int]
        let pe_mode, activation_function: String
    }
    struct Turn: Decodable {
        let turn_token_ids, chunk_encoder_frames: [Int]
        let audio_start_token_id, audio_end_token_id, turn_slot_token_id, preroll_chunks: Int
        let state_token_ids: State
        let mel_calibration: Calibration
        let feedback: String
        struct State: Decodable { let idle, playing: Int }
        struct Calibration: Decodable {
            let floor: Float
            let center: Bool
            let n_fft, hop_length, sample_rate, n_mels: Int
        }
    }
    struct Frontend: Decodable {
        let sample_rate, n_fft, hop_length, n_mels, pad_multiple: Int
        let mel_center: Bool
    }
    struct Text: Decodable {
        let layernorm_zero_centered_gamma, rotary_interleaved, use_qk_norm, tie_word_embeddings: Bool
        let mlp_layer_types: [String]
    }
    let component: FishComponent
    let text: Q35TextConfig
    let turn: Turn?

    enum CodingKeys: String, CodingKey {
        case component = "model_type", encoder = "audio_encoder_config", text = "text_config"
        case audioPad = "audio_pad_token_id", turn = "turn_detection", frontend = "fish_audio_frontend"
    }

    static func load(_ root: URL) throws -> Self {
        try JSONDecoder().decode(Self.self, from: Data(contentsOf: root.appending(path: "config.json")))
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        component = try c.decode(FishComponent.self, forKey: .component)
        let audio = try c.decode(Encoder.self, forKey: .encoder)
        text = try c.decode(Q35TextConfig.self, forKey: .text)
        let flags = try c.decode(Text.self, forKey: .text)
        turn = try c.decodeIfPresent(Turn.self, forKey: .turn)
        let atd = component == .atd
        let depth = atd ? 32 : 40
        guard try c.decode(Int.self, forKey: .audioPad) == 248076,
              audio.d_model == 1280, audio.encoder_layers == 32, audio.encoder_attention_heads == 20,
              audio.encoder_ffn_dim == 5120, audio.output_dim == text.hiddenSize,
              audio.downsample_hidden_size == 480, audio.num_mel_bins == 128, audio.n_window == 50,
              audio.attention_window_size == [255, 0], audio.pe_mode == "rope", audio.rope_base == 10000,
              audio.activation_function == "gelu", flags.layernorm_zero_centered_gamma, flags.use_qk_norm,
              !flags.rotary_interleaved, flags.tie_word_embeddings == atd,
              flags.mlp_layer_types == Array(repeating: atd ? "dense" : "moe", count: depth),
              text.modelType == (atd ? "fish_atd_text" : "fish_omni_text"),
              text.hiddenSize == (atd ? 2560 : 2048), text.vocabSize == 252288, text.eosTokenId == 248046,
              text.numHiddenLayers == depth, text.numAttentionHeads == 16, text.headDim == 256,
              text.numKeyValueHeads == (atd ? 4 : 2), text.attnOutputGate, !text.attentionBias,
              text.linearNumKeyHeads == 16, text.linearNumValueHeads == 32, text.linearConvKernelDim == 4,
              text.linearKeyHeadDim == 128, text.linearValueHeadDim == 128,
              text.layerTypes == (0..<depth).map({ $0 % 4 == 3 ? "full_attention" : "linear_attention" }),
              text.intermediateSize == (atd ? 9216 : 512), text.numExperts == (atd ? 0 : 256),
              text.numExpertsPerTok == (atd ? 0 : 8), text.ropeParameters.partialRotaryFactor == 0.25,
              text.ropeParameters.ropeTheta == 10_000_000, text.maxPositionEmbeddings == 262144 else {
            throw FishError("Unsupported audio encoder or hybrid language model.")
        }
        if atd {
            guard let turn, turn.turn_token_ids == [252230, 252221, 252231, 252232, 252227, 252233, 252234, 252229],
                  turn.audio_start_token_id == 248070, turn.audio_end_token_id == 248071,
                  turn.turn_slot_token_id == 252237, turn.state_token_ids.idle == 252236,
                  turn.state_token_ids.playing == 252235, turn.chunk_encoder_frames == [35, 39],
                  turn.preroll_chunks == 4, turn.feedback == "none", !turn.mel_calibration.center,
                  turn.mel_calibration.n_fft == 400, turn.mel_calibration.hop_length == 160,
                  turn.mel_calibration.sample_rate == 16000, turn.mel_calibration.n_mels == 128,
                  turn.mel_calibration.floor.isFinite else { throw FishError("Unsupported turn vocabulary or calibration.") }
        } else {
            let f = try c.decode(Frontend.self, forKey: .frontend)
            guard f.sample_rate == 16000, f.n_fft == 400, f.hop_length == 160, f.n_mels == 128,
                  !f.mel_center, f.pad_multiple == 640, text.moeIntermediateSize == 512,
                  text.sharedExpertIntermediateSize == 512 else { throw FishError("Unsupported Thinker configuration.") }
        }
    }

    func backboneConfig() throws -> Q35Config {
        struct Bridge: Encodable {
            let model_type: String
            let text_config: Q35TextConfig
            let quantization: Q35QuantizationConfig?
        }
        let bridge = Bridge(model_type: text.modelType, text_config: text,
                            quantization: component == .thinker ? .init(groupSize: 64, bits: 4) : nil)
        return try JSONDecoder().decode(Q35Config.self, from: JSONEncoder().encode(bridge))
    }
}

final class FishModel: Module {
    private(set) var cachedBanks = 0
    @ModuleInfo(key: "audio_encoder") var encoder: FishAudioEncoder
    @ModuleInfo var backbone: Drama3Backbone
    @ModuleInfo(key: "lm_head") var head: Linear?

    init(config: FishConfiguration, realtime: Bool = false) throws {
        let text = config.text
        _encoder.wrappedValue = FishAudioEncoder(output: text.hiddenSize)
        _backbone.wrappedValue = Drama3Backbone(config: try config.backboneConfig(), realtime: realtime)
        _head.wrappedValue = config.component == .thinker ? Linear(text.hiddenSize, text.vocabSize, bias: false) : nil
    }

    func embed(_ ids: [Int]) -> MLXArray {
        backbone.embeddings(MLXArray(ids.map(Int32.init)).reshaped(1, -1))
    }

    // Linear attention also exposes a derived normalization buffer through MLX.
    var checkpointShapes: [String: [Int]] {
        Dictionary(uniqueKeysWithValues: parameters().flattened()
            .filter { !$0.0.hasSuffix(".qkNormWeightBF16") }
            .map { ($0.0, $0.1.shape) })
    }

    struct Weight {
        let name: String
        let destinations: [String]
        var expert: Bool { destinations.count > 1 }
    }

    /// Reject missing or mismatched shards before loading the first large expert bank.
    func weightPlan(_ names: [String], component: FishComponent) throws -> [Weight] {
        var remaining = Set(checkpointShapes.keys)
        var plan = [Weight]()
        for name in names.sorted() {
            if name.hasPrefix("mtp."), component == .thinker { continue }
            let key = name.replacingOccurrences(of: "model.language_model.", with: "backbone.", options: .anchored)
            let targets: [String]
            if let range = key.range(of: ".mlp.experts.") {
                let base = String(key[..<range.lowerBound]) + ".mlp.switch_mlp."
                let projections: [String]
                switch key[range.upperBound...] {
                case "gate_up_proj": projections = ["gate_proj", "up_proj"]
                case "down_proj": projections = ["down_proj"]
                default: throw FishError("Unknown expert bank \(name).")
                }
                targets = projections.flatMap { projection in
                    ["weight", "scales", "biases"].map { base + projection + "." + $0 }
                }
            } else {
                targets = [key]
            }
            for target in targets where remaining.remove(target) == nil {
                throw FishError("Unexpected or duplicate weight \(name).")
            }
            plan.append(Weight(name: name, destinations: targets))
        }
        guard remaining.isEmpty else { throw FishError("Missing weights \(remaining.sorted().prefix(5)).") }
        return plan
    }

    static func load(_ root: URL, config: FishConfiguration, expertCache: URL? = nil,
                     realtime: Bool = false) throws -> FishModel {
        let source = try Drama3Weights(root: root)
        let model = try FishModel(config: config, realtime: realtime)
        let plan = try model.weightPlan(Array(source.index.weightMap.keys), component: config.component)
        let shapes = model.checkpointShapes
        for item in plan {
            let metadata = try source.metadata(item.name)
            let key = item.destinations[0]
            var shape = metadata.shape
            if item.expert {
                let fused = item.destinations.count == 6
                guard shape == (fused ? [256, 1024, 2048] : [256, 2048, 512]) else {
                    throw FishError("Incompatible expert bank \(item.name).")
                }
            } else {
                if key.hasSuffix(".conv1d.weight"), shape.count == 3 { shape.swapAt(1, 2) }
                if key.hasPrefix("audio_encoder.conv2d"), shape.count == 4 {
                    shape = [shape[0], shape[2], shape[3], shape[1]]
                }
                guard shapes[key] == shape else { throw FishError("Incompatible shape for \(item.name).") }
            }
            guard ["BF16", "F32"].contains(metadata.dtype) else { throw FishError("Unsupported dtype for \(item.name).") }
        }
        let cache = try expertCache.map {
            try FishExpertCache(directory: $0, root: root, shards: source.index.shardFilenames)
        }
        // Validate the complete source before accepting any cached bank.
        for item in plan {
            try Task.checkCancellation()
            let tensors: [MLXArray]
            if item.expert {
                let fused = item.destinations.count == 6
                func pack() throws -> [MLXArray] { try packExperts(source.read(item.name), fused: fused) }
                if let cache {
                    let metadata = try source.metadata(item.name)
                    let bank = FishExpertCache.Bank(name: item.name, shape: metadata.shape, fused: fused,
                                                    dtype: metadata.dtype == "BF16" ? .bfloat16 : .float32)
                    let result = try cache.tensors(bank, pack: pack)
                    tensors = result.arrays
                    if result.hit { model.cachedBanks += 1 }
                } else {
                    tensors = try pack()
                }
            } else {
                var value = try source.read(item.name)
                if item.name.hasSuffix(".conv1d.weight") { value = value.transposed(0, 2, 1) }
                if item.name.hasPrefix("audio_encoder.conv2d"), value.ndim == 4 { value = value.transposed(0, 2, 3, 1) }
                tensors = [value]
            }
            let parameters = Array(zip(item.destinations, tensors))
            try model.update(parameters: ModuleParameters.unflattened(parameters), verify: .noUnusedKeys)
            MLX.eval(tensors)
            if item.expert { Memory.clearCache() }
        }
        if config.component == .thinker {
            for layer in 0..<config.text.numHiddenLayers {
                try Task.checkCancellation()
                model.backbone.prepareFusedExperts(layer: layer)
                Memory.clearCache()
            }
        }
        return model
    }

    static func packExperts(_ bank: MLXArray, fused: Bool) throws -> [MLXArray] {
        let pieces = fused ? bank.split(parts: 2, axis: 1) : [bank]
        return try pieces.flatMap { part in
            let packed = MLX.quantized(part, groupSize: 64, bits: 4)
            guard let bias = packed.biases else { throw FishError("Missing affine bias.") }
            return [packed.wq, packed.scales, bias]
        }
    }
}
