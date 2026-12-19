import Foundation

enum FishRealtimeResources {
    static func files(atd: Bool) -> [String] {
        let count = atd ? 2 : 15
        let shards = (1...count).map { String(format: "model-%05d-of-%05d.safetensors", $0, count) }
        let tokenizer = atd ? [] : ["tokenizer.json", "tokenizer_config.json"]
        return ["config.json", "model.safetensors.index.json"] + shards + tokenizer
    }

    static func spec(atd: Bool) -> ManagedModelSpec {
        let id: ManagedModelID = atd ? .fishRealtimeATD : .fishRealtimeThinker
        let repo = atd ? "fishaudio/realtime1-mini-atd" : "fishaudio/realtime1-mini-thinker"
        let revision = atd ? "86d58f08907d3c9f304eff936109f586516fb2d2" : "ef956067ef3ec89fc59d9391719b5472854d8a59"
        return ManagedModelSpec(
            id: id.rawValue, category: .audio, installShape: .directoryRoot,
            hubFallback: .init(repoId: repo, revision: revision, patterns: files(atd: atd) + ["LICENSE", "README.md"]),
            upstreamRepoId: repo, upstreamRevision: revision,
            usageRestriction: ManagedModelCatalog.usageRestriction(
                summary: "Built with Fish Audio. Review the Fish Audio Community License 1.1 before use.",
                license: "Fish Audio Community License 1.1", sourceRepoId: repo, sourceRevision: revision,
                licenseURL: "https://huggingface.co/\(repo)/blob/\(revision)/LICENSE"
            ),
            validationKind: atd ? .fishRealtimeATD : .fishRealtimeThinker,
            runtimeAutoDownloadAllowed: false,
            estimatedDownloadBytes: atd ? 9_729_000_000 : 72_360_000_000,
            defaultCLICommands: ["speech realtime"], apiAvailability: .cliOnly,
            manifestTemplate: .init(
                engine: atd ? .fishRealtimeATD : .fishRealtimeThinker,
                family: .audio, tier: .base, variant: .standard, precision: .bf16,
                supports: atd ? [.turnDetection] : [.audioUnderstanding], components: .rootText
            ),
            capability: .init(
                atd ? "Fish Realtime1-Mini ATD" : "Fish Realtime1-Mini Thinker",
                atd ? "Detect speaking turns and interruptions in 320 ms steps."
                    : "Answer spoken questions directly from audio with native Q4 expert packing.",
                minimum: atd ? 16 : 36, recommended: atd ? 24 : 48
            )
        )
    }
}
