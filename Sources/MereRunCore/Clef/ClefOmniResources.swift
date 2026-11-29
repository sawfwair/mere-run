import Foundation
import MereRunQwenModel

public enum ClefOmniCatalog {
    public static let modelID = "text-decide-clef-omni"
    public static let repository = "Cloudflare/clef-omni"
    public static let revision = "0db1cd2607d76a7bdb2a382f659e7b313079f84b"
    public static let hubFallback = HubFallbackConfig(repoId: repository, revision: revision, patterns: ClefCatalog.files)

    package static func configuration(root: URL) throws -> (Qwen3OmniConfiguration, ClefHeadConfiguration) {
        let config = try Qwen3OmniConfiguration.decode(Data(contentsOf: root.appending(path: "config.json")))
        let head = try JSONDecoder().decode(ClefHeadConfiguration.self, from: Data(contentsOf: root.appending(path: "joint_head_config.json")))
        try head.validate(backboneHiddenSize: config.thinkerConfig.textConfig.hiddenSize)
        // The reference uses Whisper audio and Qwen2-VL image/video preprocessing.
        struct Processor: Decodable {
            struct Features: Decodable { let sampling_rate: Int; let feature_size: Int; let n_fft: Int; let hop_length: Int }
            struct Visual: Decodable {
                let patch_size: Int; let temporal_patch_size: Int; let merge_size: Int
                let image_mean: [Float]; let image_std: [Float]; let resample: Int
                let rescale_factor: Double
                let do_resize: Bool; let do_rescale: Bool; let do_normalize: Bool; let do_convert_rgb: Bool
                var supported: Bool {
                    patch_size == 16 && temporal_patch_size == 2 && merge_size == 2 && resample == 3
                        && image_mean == [0.5, 0.5, 0.5] && image_std == [0.5, 0.5, 0.5]
                        && abs(rescale_factor - 1 / 255.0) < 1e-12
                        && do_resize && do_rescale && do_normalize && do_convert_rgb
                }
            }
            let processor_class: String
            let feature_extractor: Features
            let image_processor: Visual
            let video_processor: Visual
        }
        let processor = try JSONDecoder().decode(Processor.self, from: Data(contentsOf: root.appending(path: "processor_config.json")))
        guard processor.processor_class == "Qwen3OmniMoeProcessor", processor.feature_extractor.sampling_rate == 16_000,
              processor.feature_extractor.feature_size == 128, processor.feature_extractor.n_fft == 400,
              processor.feature_extractor.hop_length == 160,
              processor.image_processor.supported, processor.video_processor.supported else {
            throw ClefError.invalidConfiguration("Clef Omni requires its native 16 kHz / 128-bin Whisper processor.")
        }
        return (config, head)
    }

    package static func validate(root: URL, fileManager: FileManager = .default) -> [URL] {
        let required = ["config.json", "tokenizer.json", "tokenizer_config.json", "processor_config.json",
                        "joint_head_config.json", "joint_head.safetensors", "model.safetensors.index.json"]
        let missing = required.map { root.appending(path: $0) }.filter { !fileManager.fileExists(atPath: $0.path) }
        guard missing.isEmpty else { return missing }
        do {
            _ = try configuration(root: root)
            let indexURL = root.appending(path: "model.safetensors.index.json")
            let index = try JSONDecoder().decode(HFSafetensorsIndex.self, from: Data(contentsOf: indexURL))
            guard index.weightMap["thinker.model.embed_tokens.weight"] != nil,
                  index.weightMap["thinker.lm_head.weight"] != nil else { return [indexURL] }
            return Set(index.weightMap.filter { $0.key.hasPrefix("thinker.") }.values)
                .map { root.appending(path: $0) }.filter { !fileManager.fileExists(atPath: $0.path) }
        } catch {
            return [root.appending(path: "config.json")]
        }
    }
}
