import Crypto
import Foundation

/// Only the original mixed ModelOpt release has this tensor layout and prompt contract.
public enum NemotronDecisionCatalog {
    public static let modelID = ManagedModelID.nemotronDecision8BNVFP4.rawValue
    public static let repository = "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4"
    public static let revision = "ef1a265d1bb1cf78685ef48cf249a9e3e0b28535"
    static let fallback = HubFallbackConfig(
        repoId: repository, revision: revision,
        patterns: ["config.json", "decision.json", "decision_template.jinja", "tokenizer.json",
                   "tokenizer_config.json", "model.safetensors", "LICENSE", "NOTICE", "README.md"]
    )

    public static func isLocalCheckpoint(_ root: URL) -> Bool {
        struct Identity: Decodable { let architectures: [String] }
        guard let data = try? Data(contentsOf: root.appending(path: "config.json")),
              let identity = try? JSONDecoder().decode(Identity.self, from: data) else { return false }
        return identity.architectures.contains("NemotronForDecision")
    }

    private static func digest(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    package static func invalidResources(root: URL, includeWeights: Bool) -> [URL] {
        let pins = [
            ("config.json", "3ee129cde6d52b14ac8c2f6b24604cefa72b5d2d3932ffdf1bc59797e214d194"),
            ("decision.json", "8bc641b0cb55b7417fe3837bb5ac9d66b017bd8b58241c5bbcd7e8b0165a9bdc"),
            ("decision_template.jinja", "46c2631b0e2ea5b3e96263222099f018c63c66c44acae75c646b3c3adc415bf8"),
            ("tokenizer_config.json", "6acf5cc3be4935b5128dea755b2770a548614cafd00e0ef6f372cf30f7fa65eb"),
            ("tokenizer.json", "623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7")
        ]
        var invalid = pins.compactMap { name, expected -> URL? in
            let url = root.appending(path: name)
            guard let data = try? Data(contentsOf: url), digest(data) == expected else { return url }
            return nil
        }
        if includeWeights {
            let url = root.appending(path: "model.safetensors")
            if !validHeader(url) { invalid.append(url) }
        }
        return invalid
    }

    /// Pins all 924 tensor names, dtypes, shapes and byte ranges without reading the payload.
    package static func validHeader(_ url: URL) -> Bool {
        guard let file = try? FileHandle(forReadingFrom: url) else { return false }
        defer { try? file.close() }
        guard let header = try? file.read(upToCount: 100_352),
              digest(header) == "e8a1d0d2b98c001a612f529715a22b7530519c3813d9cb19511acaa1145d5665",
              (try? file.seekToEnd()) == 7_090_089_840 else { return false }
        return true
    }
}
