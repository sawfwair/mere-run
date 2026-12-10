import Foundation
import MereRunContract

package enum MingDesignLayerResources {
    package static let modelID = ManagedModelID.mingDesignLayer.rawValue
    private static let repository = MereRunCapabilityCatalog.mingDesignLayerRepository
    private static let revision = "04efc48b8efc5132ec1e46eb24e1835a1077969e"

    private static let fixedFiles = [
        "mllm/config.json", "mllm/tokenizer.json", "mllm/tokenizer_config.json",
        "connector/config.json", "mlp/config.json", "mlp/model.safetensors",
        "scheduler/scheduler_config.json", "transformer/config.json", "vae/config.json",
        "vae/diffusion_pytorch_model.safetensors",
    ]
    private static let indices = [
        "mllm/model.safetensors.index.json",
        "connector/model.safetensors.index.json",
        "transformer/diffusion_pytorch_model.safetensors.index.json",
    ]

    static let spec = ManagedModelSpec(
        id: modelID, category: .image, installShape: .directoryRoot,
        hubFallback: .init(repoId: repository, revision: revision, patterns: fixedFiles + indices + [
            "mllm/*.safetensors", "connector/*.safetensors", "transformer/*.safetensors", "LICENSE"
        ]),
        upstreamRepoId: repository, upstreamRevision: revision,
        validationKind: .mingDesignLayer, runtimeAutoDownloadAllowed: false,
        estimatedDownloadBytes: 20_504_756_565,
        defaultCLICommands: ["image decompose"], apiAvailability: .cliOnly,
        manifestTemplate: .init(
            engine: .mingDesignLayer, family: .mingDesignLayer, tier: .latest, variant: .base, precision: .int4,
            quantization: .init(bits: 4, groupSize: 64, scheme: "mlx-affine-mixed-4-8"),
            defaults: .init(steps: 12, cfg: 2), supports: [.layerDecomposition],
            components: .init(
                tokenizer: .local(path: "mllm"), textEncoder: .local(path: "mllm"),
                transformer: .local(path: "transformer"), vae: .local(path: "vae"),
                scheduler: .local(path: "scheduler")
            ), upstream: .specPinned
        ),
        capability: .init(
            "Image, Ming Image 0.2 Design Layer Q4",
            "Decomposes designs and character illustrations into editable transparent layers.",
            minimum: 32, recommended: 48
        )
    )

    package static func isLayerCheckpoint(_ root: URL) -> Bool {
        struct Transformer: Decodable {
            let multiFrameOutput: Bool
            let alignmentPaddingMode: String

            enum CodingKeys: String, CodingKey {
                case multiFrameOutput = "multi_frame_output"
                case alignmentPaddingMode = "alignment_padding_mode"
            }
        }
        guard let data = try? Data(contentsOf: root.appendingPathComponent("transformer/config.json")),
              let config = try? JSONDecoder().decode(Transformer.self, from: data) else { return false }
        return config.multiFrameOutput && config.alignmentPaddingMode == "learned"
    }

    private struct ShardIndex: Decodable {
        let weightMap: [String: String]

        enum CodingKeys: String, CodingKey {
            case weightMap = "weight_map"
        }
    }

    package static func missingFiles(in root: URL, fileManager: FileManager = .default) -> [URL] {
        var missing = fixedFiles.map { root.appendingPathComponent($0) }.filter {
            !fileManager.fileExists(atPath: $0.path)
        }
        for index in indices {
            let url = root.appendingPathComponent(index)
            guard let data = try? Data(contentsOf: url),
                  let index = try? JSONDecoder().decode(ShardIndex.self, from: data),
                  !index.weightMap.isEmpty else {
                // The full checkpoint may use a single shard.
                let stem = url.lastPathComponent.replacingOccurrences(of: ".index.json", with: "")
                let single = url.deletingLastPathComponent().appendingPathComponent(stem)
                if !fileManager.fileExists(atPath: single.path) { missing.append(url) }
                continue
            }
            let files = Set(index.weightMap.values).sorted()
            for file in files {
                guard !file.contains("/"), file.hasSuffix(".safetensors") else {
                    missing.append(url)
                    break
                }
                let shard = url.deletingLastPathComponent().appendingPathComponent(file)
                if !fileManager.fileExists(atPath: shard.path) { missing.append(shard) }
            }
        }
        return missing
    }
}
