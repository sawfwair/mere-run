import Foundation

public enum UnlimitedSVGResources {
    public static let modelID = "vision-vectorize-unlimited-svg"
    public static let repository = "baidu/Unlimited-SVG"
    public static let revision = "b639846504cd82058351bd2db65da17c4a848b6c"
    public static let maximumOutputTokens = 30_000
    public static let shard = "model-00001-of-000001.safetensors"
    public static let files = [
        "config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "model.safetensors.index.json", shard
    ]

    public static func missingFiles(root: URL, fileManager: FileManager = .default) -> [URL] {
        files.map { root.appendingPathComponent($0) }.filter { !fileManager.fileExists(atPath: $0.path) }
    }
}
