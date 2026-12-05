import Foundation

extension ManagedModelCatalog {
    static let medGemma2Specs: [ManagedModelSpec] = [
        medGemma2(
            id: ManagedModelID.medGemma2E4B.rawValue, size: "E4B",
            revision: "1725bb00c8aad205f79ccb810c8bdfe24b8c1960",
            estimatedDownloadBytes: 5_165_000_000, minimum: 16, recommended: 24, supportsAudio: true
        ),
        medGemma2(
            id: ManagedModelID.medGemma2A4B.rawValue, size: "26B-A4B",
            revision: "399439b15050517423968583d61dbaed2d640a5a",
            estimatedDownloadBytes: 15_356_000_000, minimum: 24, recommended: 32, supportsAudio: false
        ),
    ]

    private static func medGemma2(
        id: String, size: String, revision: String,
        estimatedDownloadBytes: Int64, minimum: Int, recommended: Int, supportsAudio: Bool
    ) -> ManagedModelSpec {
        let repository = "nativ-community/medgemma-2-\(size)-it-4bit"
        return ManagedModelSpec(
            id: id, category: .visionChat, installShape: .directoryRoot,
            hubFallback: HubFallbackConfig(repoId: repository, revision: revision, patterns: Gemma4Resources.snapshotPatterns),
            upstreamRepoId: repository, upstreamRevision: revision,
            usageRestriction: usageRestriction(
                summary: "MedGemma 2 is governed by the Health AI Developer Foundations Terms of Use.",
                license: "Health AI Developer Foundations Terms of Use",
                sourceRepoId: repository, sourceRevision: revision,
                licenseURL: "https://developers.google.com/health-ai-developer-foundations/terms"
            ),
            validationKind: .gemma4Unified,
            runtimeAutoDownloadAllowed: false,
            estimatedDownloadBytes: estimatedDownloadBytes,
            defaultCLICommands: ["text chat", "api serve"],
            apiProfile: .gemma4(inputModalities: supportsAudio ? [.text, .image, .video, .audio] : [.text, .image, .video]),
            manifestTemplate: .init(
                engine: .gemma4, family: .gemma, tier: supportsAudio ? .small : .large, variant: .standard,
                precision: .int4, quantization: .init(bits: 4, groupSize: 64, scheme: "mlx-affine"),
                supports: supportsAudio ? [.chat, .visionChat, .videoUnderstanding, .audioUnderstanding] : [.chat, .visionChat, .videoUnderstanding],
                components: .rootText
            ),
            capability: .init(
                "MedGemma 2 \(size) 4-bit",
                supportsAudio
                    ? "Runs MedGemma 2 E4B text, image, video, and audio inference through native Swift and MLX."
                    : "Runs MedGemma 2 26B-A4B text, image, and video inference through native Swift and MLX.",
                minimum: minimum, recommended: recommended
            )
        )
    }
}
