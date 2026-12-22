import Foundation

struct Ideogram46Resources {
    static let modelID = ModelResolver.ModelID.ideogram46Dev.rawValue
    static let repoID = "ideogram-ai/Ideogram-4.6-dev"
    static let revision = "48eb1ca3d883642d8c2ca6fc6b869a68329a3f84"
    static let mlx8BitModelID = ModelResolver.ModelID.ideogram46DevMLX8Bit.rawValue
    static let mlx8BitRepoID = "Sawfwair/Ideogram-4.6-dev-MLX-8bit"
    static let mlx8BitRevision = "dfcf4c0fa7cc224720477375dc6063586b4d10a5"
    static let mlx8BitTransformer = "transformer.safetensors"
    static let mlx8BitGroupSize = 64
    static let licenseURL =
        "https://github.com/ideogram-oss/ideogram4.6/blob/main/model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL"
    static let transformerIndex = "transformer/diffusion_pytorch_model.safetensors.index.json"
    static let transformerShards = [
        "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
        "transformer/diffusion_pytorch_model-00002-of-00002.safetensors",
    ]
    private static let sharedFiles = [
        "scheduler/scheduler_config.json",
        "text_encoder/config.json",
        "text_encoder/model.safetensors",
        "tokenizer/tokenizer.json",
        "tokenizer/tokenizer_config.json",
        "transformer/config.json",
        "vae/config.json",
        "vae/diffusion_pytorch_model.safetensors",
    ]
    static let required = sharedFiles + ["model_index.json", transformerIndex] + transformerShards
    static let snapshotPatterns = required + ["model_licenses/*", "README.md", "tokenizer/chat_template.jinja"]
    static let mlx8BitRequired = sharedFiles + [mlx8BitTransformer]
    static let mlx8BitSnapshotPatterns = mlx8BitRequired + [
        "tokenizer/chat_template.jinja", "LICENSE", "Notice", "LICENSE-APACHE-2.0", "THIRD_PARTY_NOTICES", "README.md",
    ]

    static let maxPixels = 4_096 * 4_096
    static let outputSizeDescription =
        "Use dimensions from 256 to 8192 in multiples of 16, at most 16,777,216 pixels, with an aspect ratio up to 6:1."

    let root: URL
    let mlx8Bit: Bool

    init(root: URL, mlx8Bit: Bool = false) {
        self.root = root
        self.mlx8Bit = mlx8Bit
    }

    func missingFiles(fileManager: FileManager = .default) -> [URL] {
        let required = mlx8Bit ? Self.mlx8BitRequired : Self.required
        return required.map { root.appending(path: $0) }.filter {
            var isDirectory: ObjCBool = false
            return !fileManager.fileExists(atPath: $0.path, isDirectory: &isDirectory) || isDirectory.boolValue
        }
    }

    static func matchesMLX8BitMetadata(_ metadata: [String: String]) -> Bool {
        metadata["architecture"] == "mere.run Ideogram 4.6 Dev transformer"
            && metadata["source"] == repoID && metadata["revision"] == revision
            && metadata["quantization"] == "affine" && metadata["bits"] == "8"
            && metadata["group_size"] == String(mlx8BitGroupSize)
    }

    static func bundledManifest(at root: URL, fileManager: FileManager = .default) -> MereRunModelManifest? {
        let resources = Self(root: root, mlx8Bit: true)
        guard resources.missingFiles(fileManager: fileManager).isEmpty,
              let metadata = try? SafetensorsStreamingLoader.fileMetadata(url: root.appending(path: mlx8BitTransformer)),
              matchesMLX8BitMetadata(metadata) else { return nil }
        return MereRunModelManifest.template(for: .ideogram46DevMLX8Bit)
    }

    static func supportsOutput(width: Int, height: Int) -> Bool {
        (256...8_192).contains(width) && (256...8_192).contains(height)
            && width.isMultiple(of: 16) && height.isMultiple(of: 16)
            && width * height <= maxPixels && max(width, height) <= 6 * min(width, height)
    }
}

extension MereRunModelManifest {
    var usesIdeogram46: Bool { engine == .ideogram4 && variant == .distilled }
    var usesIdeogram46MLX8Bit: Bool { usesIdeogram46 && precision == .int8 }
}
