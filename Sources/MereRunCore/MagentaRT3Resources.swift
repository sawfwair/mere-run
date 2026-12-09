import Foundation

public struct MagentaRT3Resources: Sendable {
    public static let modelID = ModelResolver.ModelID.magentaRT3Base.rawValue
    public static let repository = "google/magenta-realtime-3"
    public static let revision = "d432ee581d834114ee99e1b11cca1b1d91f5b61b"
    static let requiredPaths = [
        "models/mrt3_base/mrt3_base.mlxfn",
        "models/mrt3_base/mrt3_base_state.safetensors",
        "resources/musiccoca/audio_preprocessor.tflite",
        "resources/musiccoca/mapper.tflite",
        "resources/musiccoca/music_encoder.tflite",
        "resources/musiccoca/pretrained_vector_quantizer.tflite",
        "resources/musiccoca/spm.model",
        "resources/musiccoca/text_encoder.tflite",
        "resources/spectrostream/spectrostream_encoder_step.mlxfn",
        "resources/spectrostream/spectrostream_encoder_step_state.safetensors",
    ]

    public let rootURL: URL

    public init(rootURL: URL) {
        self.rootURL = rootURL
    }

    public func validate(fileManager: FileManager = .default) -> [URL] {
        Self.requiredPaths.map { rootURL.appendingPathComponent($0) }.filter {
            var directory: ObjCBool = false
            return !fileManager.fileExists(atPath: $0.path, isDirectory: &directory)
                || directory.boolValue || !fileManager.isReadableFile(atPath: $0.path)
        }
    }
}
