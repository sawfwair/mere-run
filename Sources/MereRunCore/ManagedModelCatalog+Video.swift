import Foundation

extension ManagedModelCatalog {
    static let videoSpecs: [ManagedModelSpec] = [
        ManagedModelSpec(
            id: ManagedModelID.ltxVideoAV.rawValue,
            category: .video,
            installShape: .structuredRoot,
            hubFallback: HubFallbackConfig(
                repoId: "mlx-community/LTX-2-distilled-bf16",
                revision: ltx2DistilledRevision,
                patterns: [
                    "LICENSE*",
                    "README.md",
                    "ltx-2-19b-distilled.safetensors",
                    "ltx-2-spatial-upscaler-x2-1.0.safetensors",
                    "text_encoder/*",
                    "tokenizer/*",
                ]
            ),
            upstreamRepoId: "mlx-community/LTX-2-distilled-bf16",
            upstreamRevision: ltx2DistilledRevision,
            usageRestriction: ltxUsageRestriction(
                sourceRepoId: "mlx-community/LTX-2-distilled-bf16",
                sourceRevision: ltx2DistilledRevision
            ),
            validationKind: .ltxVideo,
            runtimeAutoDownloadAllowed: false,
            estimatedDownloadBytes: 93_069_609_104,
            defaultCLICommands: ["video generate", "video export-latents"],
            manifestTemplate: .init(
                engine: .ltxVideo,
                family: .video,
                tier: .latest,
                variant: .distilled,
                precision: .bf16,
                defaults: .init(steps: 8, cfg: 1.0),
                supports: [.videoGeneration],
                upstream: .spec
            ),
            capability: .init(
                "LTX-2 Distilled BF16",
                "Generates short audio-video clips with the LTX unified AV model stack.",
                minimum: 64,
                recommended: 96
            )
        ),
        ManagedModelSpec(
            id: ModelResolver.ModelID.ltxVideo23AVMLX.rawValue,
            category: .video,
            installShape: .structuredRoot,
            hubFallback: HubFallbackConfig(
                repoId: ltx23MLXUpstreamRepoId,
                revision: ltx23MLXRevision,
                patterns: ltx23MLXSnapshotPatterns
            ),
            upstreamRepoId: ltx23MLXUpstreamRepoId,
            upstreamRevision: ltx23MLXRevision,
            usageRestriction: ltxUsageRestriction(
                sourceRepoId: ltx23MLXUpstreamRepoId,
                sourceRevision: ltx23MLXRevision,
                additionalTerms: [ltxGemmaTextEncoderUsageTerm]
            ),
            validationKind: .ltxVideo23MLX,
            runtimeAutoDownloadAllowed: false,
            estimatedDownloadBytes: 120 * 1_073_741_824,
            defaultCLICommands: ["video generate", "video session"],
            companionModelIDs: [ModelResolver.ModelID.ltxGemma3TwelveB4Bit.rawValue],
            manifestTemplate: .init(
                engine: .ltxVideo,
                family: .video,
                tier: .latest,
                variant: .distilled,
                precision: .bf16,
                defaults: .init(steps: 8, cfg: 1.0),
                supports: [.videoGeneration],
                upstream: .explicit("dgrauet/ltx-2.3-mlx@main")
            ),
            capability: .init(
                "LTX 2.3 Distilled MLX",
                "Installs the standalone distilled LTX 2.3 MLX checkpoint for fast draft renders.",
                minimum: 96,
                recommended: 128
            )
        ),
        ManagedModelSpec(
            id: ModelResolver.ModelID.ltxVideo23FullMLX.rawValue,
            category: .video,
            installShape: .structuredRoot,
            hubFallback: HubFallbackConfig(
                repoId: ltx23MLXUpstreamRepoId,
                revision: ltx23MLXRevision,
                patterns: ltx23FullMLXSnapshotPatterns
            ),
            upstreamRepoId: ltx23MLXUpstreamRepoId,
            upstreamRevision: ltx23MLXRevision,
            usageRestriction: ltxUsageRestriction(
                sourceRepoId: ltx23MLXUpstreamRepoId,
                sourceRevision: ltx23MLXRevision,
                additionalTerms: [ltxGemmaTextEncoderUsageTerm]
            ),
            validationKind: .ltxVideo23FullMLX,
            runtimeAutoDownloadAllowed: false,
            resolutionFallbackIDs: [ModelResolver.ModelID.ltxVideo23A2VMLX.rawValue],
            estimatedDownloadBytes: 56_000_000_000,
            defaultCLICommands: ["video generate", "video session"],
            companionModelIDs: [ModelResolver.ModelID.ltxGemma3TwelveB4Bit.rawValue],
            manifestTemplate: .init(
                engine: .ltxVideo,
                family: .video,
                tier: .latest,
                variant: .base,
                precision: .bf16,
                defaults: .init(steps: 30, cfg: 3.0),
                supports: [.videoGeneration, .audioToVideoGeneration]
            ),
            capability: .init(
                "LTX 2.3 Full MLX",
                "Installs the final-quality dev transformer, distilled LoRA, and optional generated-audio components.",
                minimum: 96,
                recommended: 128
            )
        ),
        ManagedModelSpec(
            id: ModelResolver.ModelID.ltxVideo23A2VMLX.rawValue,
            category: .video,
            installShape: .structuredRoot,
            hubFallback: HubFallbackConfig(
                repoId: ltx23MLXUpstreamRepoId,
                revision: ltx23MLXRevision,
                patterns: ltx23A2VMLXSnapshotPatterns
            ),
            upstreamRepoId: ltx23MLXUpstreamRepoId,
            upstreamRevision: ltx23MLXRevision,
            usageRestriction: ltxUsageRestriction(
                sourceRepoId: ltx23MLXUpstreamRepoId,
                sourceRevision: ltx23MLXRevision,
                additionalTerms: [ltxGemmaTextEncoderUsageTerm]
            ),
            validationKind: .ltxVideo23A2VMLX,
            runtimeAutoDownloadAllowed: false,
            resolutionFallbackIDs: [ModelResolver.ModelID.ltxVideo23FullMLX.rawValue],
            estimatedDownloadBytes: 54_000_000_000,
            defaultCLICommands: ["video generate"],
            companionModelIDs: [ModelResolver.ModelID.ltxGemma3TwelveB4Bit.rawValue],
            manifestTemplate: .init(
                engine: .ltxVideo,
                family: .video,
                tier: .latest,
                variant: .base,
                precision: .bf16,
                defaults: .init(steps: 30, cfg: 3.0),
                supports: [.videoGeneration, .audioToVideoGeneration]
            ),
            capability: .init(
                "LTX 2.3 A2Vid MLX (compatibility)",
                "Preserves the legacy narrow A2Vid install ID; prefer video-ltx23-full-mlx for new installs.",
                minimum: 96,
                recommended: 128
            )
        ),
        ManagedModelSpec(
            id: ModelResolver.ModelID.ltxVideo25DistilledBF16.rawValue,
            category: .video,
            installShape: .structuredRoot,
            hubFallback: HubFallbackConfig(
                repoId: LTX25Resources.managedRepository,
                revision: LTX25Resources.managedRevision,
                patterns: LTX25Resources.snapshotPatterns
            ),
            upstreamRepoId: LTX25Resources.managedRepository,
            upstreamRevision: LTX25Resources.managedRevision,
            usageRestriction: ltxUsageRestriction(
                sourceRepoId: LTX25Resources.managedRepository,
                sourceRevision: LTX25Resources.managedRevision,
                additionalTerms: [ltx25GemmaTextEncoderUsageTerm]
            ),
            validationKind: .ltxVideo25,
            runtimeAutoDownloadAllowed: false,
            estimatedDownloadBytes: LTX25Resources.estimatedDownloadBytes,
            defaultCLICommands: ["video generate", "video retake", "video session", "video dub-it"],
            manifestTemplate: .init(
                engine: .ltxVideo,
                family: .video,
                tier: .latest,
                variant: .distilled,
                precision: .bf16,
                defaults: .init(steps: 8, cfg: 3.0),
                supports: [.videoGeneration]
            ),
            capability: .init(
                "LTX 2.5 Distilled BF16",
                "Generates synchronized video and audio with the BF16 LTX pipeline and a bundled MLX Q4 Gemma 4 text tower.",
                minimum: 96,
                recommended: 128
            )
        ),
        ManagedModelSpec(
            id: ModelResolver.ModelID.ltxVideo25FullBF16.rawValue,
            category: .video,
            installShape: .structuredRoot,
            hubFallback: HubFallbackConfig(
                repoId: LTX25Resources.fullManagedRepository,
                revision: LTX25Resources.fullManagedRevision,
                patterns: LTX25Resources.fullSnapshotPatterns
            ),
            upstreamRepoId: LTX25Resources.fullManagedRepository,
            upstreamRevision: LTX25Resources.fullManagedRevision,
            usageRestriction: ltxUsageRestriction(
                sourceRepoId: LTX25Resources.fullManagedRepository,
                sourceRevision: LTX25Resources.fullManagedRevision,
                additionalTerms: [ltx25GemmaTextEncoderUsageTerm]
            ),
            validationKind: .ltxVideo25,
            runtimeAutoDownloadAllowed: false,
            estimatedDownloadBytes: LTX25Resources.fullEstimatedDownloadBytes,
            defaultCLICommands: ["video generate", "video retake", "video session", "video dub-it"],
            manifestTemplate: .init(
                engine: .ltxVideo,
                family: .video,
                tier: .latest,
                variant: .base,
                precision: .bf16,
                defaults: .init(steps: 30, cfg: 3.0),
                supports: [.videoGeneration, .audioToVideoGeneration]
            ),
            capability: .init(
                "LTX 2.5 Full BF16",
                "Installs the full LTX 2.5 dev, distilled, LoRA, VAE, upscaler, and duration components for every native pipeline.",
                minimum: 96,
                recommended: 128
            )
        ),
        ManagedModelSpec(
            id: ModelResolver.ModelID.wan22TI2V5BMLX.rawValue,
            category: .video,
            installShape: .structuredRoot,
            hubFallback: HubFallbackConfig(
                repoId: Wan2Resources.managedRepoID,
                revision: Wan2Resources.managedRevision,
                patterns: Wan2Resources.snapshotPatterns
            ),
            upstreamRepoId: Wan2Resources.managedRepoID,
            upstreamRevision: Wan2Resources.managedRevision,
            validationKind: .wan22TI2VMLX,
            runtimeAutoDownloadAllowed: false,
            estimatedDownloadBytes: 24_200_000_000,
            defaultCLICommands: ["video generate"],
            manifestTemplate: .init(
                engine: .wanVideo,
                family: .video,
                tier: .base,
                variant: .base,
                precision: .bf16,
                defaults: .init(steps: 40, cfg: 5.0, sigmaShift: 5.0),
                supports: [.videoGeneration],
                components: .rootTextTransformerVAE
            ),
            capability: .init(
                "Wan2.2 TI2V 5B MLX",
                "Generates text- and image-conditioned pixel video with the native Swift MLX Wan2.2 runtime.",
                minimum: 64,
                recommended: 96
            )
        ),
        ManagedModelSpec(
            id: ModelResolver.ModelID.miniMaxH3FL2VAMLX.rawValue,
            category: .video,
            installShape: .structuredRoot,
            hubFallback: HubFallbackConfig(
                repoId: MiniMaxH3Resources.artifactRepository,
                revision: MiniMaxH3Resources.artifactRevision,
                patterns: MiniMaxH3Resources.compactArtifactFiles
            ),
            upstreamRepoId: MiniMaxH3Resources.artifactRepository,
            upstreamRevision: MiniMaxH3Resources.artifactRevision,
            usageRestriction: miniMaxH3UsageRestriction,
            validationKind: .miniMaxH3MLX,
            runtimeAutoDownloadAllowed: false,
            estimatedDownloadBytes: 46_250_104_566,
            defaultCLICommands: ["video generate"],
            manifestTemplate: .init(
                engine: .miniMaxH3,
                family: .video,
                tier: .latest,
                variant: .distilled,
                precision: .int4,
                quantization: .init(bits: 4, groupSize: 64, scheme: "mlx-affine"),
                defaults: .init(steps: 31, cfg: 1.0, sigmaShift: 12.0),
                supports: [.videoGeneration],
                components: .rootTextTransformerVAE
            ),
            capability: .init(
                "MiniMax-H3 FL2VA MLX (legacy Q4)",
                "Preserves compatibility with the original compact Q4 package; prefer the BF16 or 8-bit model for quality.",
                minimum: 96,
                recommended: 128
            )
        ),
        ManagedModelSpec(
            id: ModelResolver.ModelID.miniMaxH3FL2VABF16MLX.rawValue,
            category: .video,
            installShape: .structuredRoot,
            hubFallback: HubFallbackConfig(
                repoId: MiniMaxH3Resources.compactBF16ArtifactRepository,
                revision: MiniMaxH3Resources.compactBF16ArtifactRevision,
                patterns: MiniMaxH3Resources.compactBF16AndQ8ArtifactFiles
            ),
            upstreamRepoId: MiniMaxH3Resources.compactBF16ArtifactRepository,
            upstreamRevision: MiniMaxH3Resources.compactBF16ArtifactRevision,
            usageRestriction: miniMaxH3UsageRestriction,
            validationKind: .miniMaxH3MLX,
            runtimeAutoDownloadAllowed: false,
            estimatedDownloadBytes: 77_094_088_403,
            defaultCLICommands: ["video generate"],
            manifestTemplate: .init(
                engine: .miniMaxH3,
                family: .video,
                tier: .latest,
                variant: .base,
                precision: .bf16,
                defaults: .init(steps: 31, cfg: 1.0, sigmaShift: 12.0),
                supports: [.videoGeneration],
                components: .rootTextTransformerVAE
            ),
            capability: .init(
                "MiniMax-H3 FL2VA BF16 MLX",
                "Uses the faithful BF16 H3 transformer for maximum visual quality while reusing the native tokenizer, conditioner, and audio/video decoders.",
                minimum: 96,
                recommended: 128
            )
        ),
        ManagedModelSpec(
            id: ModelResolver.ModelID.miniMaxH3FL2VAQ8MLX.rawValue,
            category: .video,
            installShape: .structuredRoot,
            hubFallback: HubFallbackConfig(
                repoId: MiniMaxH3Resources.q8ArtifactRepository,
                revision: MiniMaxH3Resources.q8ArtifactRevision,
                patterns: MiniMaxH3Resources.compactBF16AndQ8ArtifactFiles
            ),
            upstreamRepoId: MiniMaxH3Resources.q8ArtifactRepository,
            upstreamRevision: MiniMaxH3Resources.q8ArtifactRevision,
            usageRestriction: miniMaxH3UsageRestriction,
            validationKind: .miniMaxH3MLX,
            runtimeAutoDownloadAllowed: false,
            estimatedDownloadBytes: 58_308_237_969,
            defaultCLICommands: ["video generate"],
            manifestTemplate: .init(
                engine: .miniMaxH3,
                family: .video,
                tier: .latest,
                variant: .distilled,
                precision: .int8,
                quantization: .init(bits: 8, groupSize: 64, scheme: "mlx-affine"),
                defaults: .init(steps: 31, cfg: 1.0, sigmaShift: 12.0),
                supports: [.videoGeneration],
                components: .rootTextTransformerVAE
            ),
            capability: .init(
                "MiniMax-H3 FL2VA 8-bit MLX",
                "Uses affine Q8 core linears with the compact exact-cache package as the smaller high-quality H3 option.",
                minimum: 96,
                recommended: 128
            )
        ),
        ManagedModelSpec(
            id: ModelResolver.ModelID.miniMaxH3FastH3VSADataFreeMLX.rawValue,
            category: .video,
            installShape: .structuredRoot,
            hubFallback: HubFallbackConfig(
                repoId: MiniMaxH3Resources.fastH3ArtifactRepository,
                revision: MiniMaxH3Resources.fastH3ArtifactRevision,
                patterns: MiniMaxH3Resources.fastH3ArtifactFiles
            ),
            upstreamRepoId: MiniMaxH3Resources.fastH3ArtifactRepository,
            upstreamRevision: MiniMaxH3Resources.fastH3ArtifactRevision,
            usageRestriction: miniMaxH3UsageRestriction,
            validationKind: .miniMaxH3MLX,
            runtimeAutoDownloadAllowed: false,
            estimatedDownloadBytes: 57_559_079_710,
            defaultCLICommands: ["video generate"],
            manifestTemplate: .init(
                engine: .miniMaxH3,
                family: .video,
                tier: .latest,
                variant: .distilled,
                precision: .int8,
                quantization: .init(bits: 8, groupSize: 64, scheme: "mlx-affine"),
                defaults: .init(steps: 5, cfg: 1.0, sigmaShift: 12.0),
                supports: [.videoGeneration],
                components: .rootTextTransformerVAE
            ),
            capability: .init(
                "MiniMax-H3 FastH3 VSA DataFree MLX",
                "Runs the premerged Q8 FastH3 student and compact VSA-H3 sparse attention with no separate model assets.",
                minimum: 96,
                recommended: 128
            )
        ),
        ManagedModelSpec(
            id: ModelResolver.ModelID.miniMaxH3Ref2VAMLX.rawValue,
            category: .video,
            installShape: .structuredRoot,
            hubFallback: HubFallbackConfig(
                repoId: MiniMaxH3Resources.ref2vaArtifactRepository,
                revision: MiniMaxH3Resources.ref2vaArtifactRevision,
                patterns: MiniMaxH3Resources.ref2vaArtifactFiles
            ),
            upstreamRepoId: MiniMaxH3Resources.ref2vaArtifactRepository,
            upstreamRevision: MiniMaxH3Resources.ref2vaArtifactRevision,
            usageRestriction: miniMaxH3UsageRestriction,
            validationKind: .miniMaxH3MLX,
            runtimeAutoDownloadAllowed: false,
            estimatedDownloadBytes: 70_941_103_245,
            defaultCLICommands: ["video generate"],
            manifestTemplate: .init(
                engine: .miniMaxH3,
                family: .video,
                tier: .latest,
                variant: .distilled,
                precision: .int8,
                quantization: .init(bits: 8, groupSize: 64, scheme: "mlx-affine"),
                defaults: .init(steps: 31, cfg: 1.0, sigmaShift: 12.0),
                supports: [.videoGeneration],
                components: .rootTextTransformerVAE
            ),
            capability: .init(
                "MiniMax-H3 Ref2VA MLX",
                "Runs the explicit-pull 8-bit Ref2VA package with ordered image, video, and audio references and synchronized generated audio.",
                minimum: 96,
                recommended: 128
            )
        ),
        ManagedModelSpec(
            id: ModelResolver.ModelID.cosmos3EdgeMLX.rawValue,
            category: .video,
            installShape: .structuredRoot,
            hubFallback: HubFallbackConfig(
                repoId: Cosmos3Resources.officialRepoID,
                revision: Cosmos3Resources.officialRevision,
                patterns: Cosmos3Resources.snapshotPatterns
            ),
            upstreamRepoId: Cosmos3Resources.officialRepoID,
            upstreamRevision: Cosmos3Resources.officialRevision,
            validationKind: .cosmos3EdgeMLX,
            runtimeAutoDownloadAllowed: false,
            estimatedDownloadBytes: 9_200_000_000,
            defaultCLICommands: [
                "video cosmos3",
                "video cosmos3 --mode reasoner",
                "world serve --backend cosmos3",
            ],
            manifestTemplate: .init(
                engine: .cosmos3Edge,
                family: .video,
                tier: .latest,
                variant: .base,
                precision: .bf16,
                defaults: .init(steps: 35, cfg: 6.0, sigmaShift: 10.0),
                supports: [.videoGeneration, .actionGeneration, .worldSimulation, .visionReasoning],
                components: .init(tokenizer: .local(path: "text_tokenizer"), textEncoder: .local(path: "."), transformer: .local(path: "transformer"), vae: .local(path: "vae"), scheduler: .local(path: "scheduler"))
            ),
            capability: .init(
                "Cosmos3-Edge MLX",
                "Runs NVIDIA Cosmos3-Edge video, action, navigation, and reasoner modes with native Swift MLX.",
                minimum: 32,
                recommended: 64
            )
        ),
        ManagedModelSpec(
            id: ModelResolver.ModelID.scail2Video14BMLX.rawValue,
            category: .video,
            installShape: .structuredRoot,
            hubFallback: HubFallbackConfig(
                repoId: SCAIL2Resources.managedRepoID,
                revision: SCAIL2Resources.managedRevision,
                patterns: SCAIL2Resources.snapshotPatterns
            ),
            upstreamRepoId: SCAIL2Resources.upstreamRepoID,
            upstreamRevision: SCAIL2Resources.upstreamRevision,
            validationKind: .scail2MLX,
            runtimeAutoDownloadAllowed: false,
            estimatedDownloadBytes: 46_648_000_000,
            defaultCLICommands: ["video animate"],
            manifestTemplate: .init(
                engine: .wanVideo,
                family: .video,
                tier: .latest,
                variant: .base,
                precision: .bf16,
                defaults: .init(steps: 40, cfg: 5.0, sigmaShift: 3.0),
                supports: [.videoGeneration],
                components: .rootTextTransformerVAE
            ),
            capability: .init(
                "SCAIL-2 14B MLX",
                "Animates or replaces masked subjects from reference images and driving videos with native Swift/MLX.",
                minimum: 96,
                recommended: 128
            )
        ),
        ManagedModelSpec(
            id: ModelResolver.ModelID.dreamXWorld5BARMLX.rawValue,
            category: .video,
            installShape: .structuredRoot,
            hubFallback: HubFallbackConfig(
                repoId: Wan2DreamXCausalResources.managedRepoID,
                revision: Wan2DreamXCausalResources.managedRevision,
                patterns: Wan2DreamXCausalResources.snapshotPatterns
            ),
            upstreamRepoId: Wan2DreamXCausalResources.upstreamRepoID,
            upstreamRevision: Wan2DreamXCausalResources.upstreamRevision,
            validationKind: .dreamXCausalMLX,
            runtimeAutoDownloadAllowed: false,
            estimatedDownloadBytes: 10_566_354_900,
            defaultCLICommands: ["world serve"],
            companionModelIDs: [ModelResolver.ModelID.wan22TI2V5BMLX.rawValue],
            manifestTemplate: .init(
                engine: .wanVideo,
                family: .video,
                tier: .latest,
                variant: .base,
                precision: .bf16,
                defaults: .init(steps: 4, cfg: 1.0, sigmaShift: 5.0),
                supports: [.videoGeneration],
                components: .init(
                    tokenizer: .model(modelID: Wan2Resources.modelID, path: "."),
                    textEncoder: .model(modelID: Wan2Resources.modelID, path: "."),
                    transformer: .local(path: "."),
                    vae: .model(modelID: Wan2Resources.modelID, path: ".")
                )
            ),
            capability: .init(
                "DreamX World 5B AR MLX",
                "Runs persistent camera-conditioned world generation with the native causal Swift MLX runtime.",
                minimum: 64,
                recommended: 128
            )
        ),
    ]

    private static let ltx2DistilledRevision = "c38acc2729229140f083c3a834041e8735ee5260"

    private static let ltx23MLXRevision = "baa5f235ea04fd9c95899d751295c4fd825ee4e2"

    private static let ltx23MLXUpstreamRepoId = "dgrauet/ltx-2.3-mlx"

    private static let ltx23MLXSnapshotPatterns = [
        "LICENSE*",
        "README.md",
        "config.json",
        "embedded_config.json",
        "split_model.json",
        "connector.safetensors",
        "transformer-distilled.safetensors",
        "vae_decoder.safetensors",
        "vae_encoder.safetensors",
        "audio_vae.safetensors",
        "vocoder.safetensors",
        "spatial_upscaler_x2_v1_1.safetensors",
        "spatial_upscaler_x2_v1_1_config.json",
        "spatial_upscaler_x1_5_v1_0.safetensors",
        "spatial_upscaler_x1_5_v1_0_config.json",
        "temporal_upscaler_x2_v1_0.safetensors",
        "temporal_upscaler_x2_v1_0_config.json",
    ]

    private static let ltx23A2VMLXSnapshotPatterns = [
        "LICENSE*",
        "README.md",
        "config.json",
        "embedded_config.json",
        "split_model.json",
        "connector.safetensors",
        "transformer-dev.safetensors",
        "ltx-2.3-22b-distilled-lora-384-1.1.safetensors",
        "vae_decoder.safetensors",
        "vae_encoder.safetensors",
        "audio_vae.safetensors",
        "spatial_upscaler_x2_v1_1.safetensors",
        "spatial_upscaler_x2_v1_1_config.json",
    ]

    private static let ltx23FullMLXSnapshotPatterns = ltx23A2VMLXSnapshotPatterns + [
        "vocoder.safetensors",
    ]

    private static let miniMaxH3UsageRestriction = usageRestriction(
        summary: "MiniMax-H3 weights may not be used, distributed, or displayed in the United States, European Union, United Kingdom, or Republic of Korea; downstream distribution also requires the Community License agreement, notice, and safeguards.",
        license: "MiniMax-H3 Community License",
        sourceRepoId: MiniMaxH3Resources.sourceRepository,
        sourceRevision: MiniMaxH3Resources.sourceRevision,
        licenseURL: "https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/ec19cc6daf5d8add9417c18e86b6b58cc6c55027/LICENSE"
    )


    private static func ltxUsageRestriction(
        sourceRepoId: String,
        sourceRevision: String,
        additionalTerms: [ManagedModelUsageTerm] = []
    ) -> ManagedModelUsageRestriction {
        let summary = "LTX-2 uses a custom community license; entities with at least USD 10M annual revenue need a paid commercial license, and acceptable-use conditions apply."
        let ltxTerm = ManagedModelUsageTerm(
            component: "model",
            license: "LTX-2 Community License Agreement",
            summary: summary,
            sourceRepoId: sourceRepoId,
            sourceRevision: sourceRevision,
            licenseURL: "https://github.com/Lightricks/LTX-2/blob/main/LICENSE.md"
        )
        return ManagedModelUsageRestriction(
            summary: summary,
            terms: [ltxTerm] + additionalTerms
        )
    }


    private static let ltxGemmaTextEncoderUsageTerm = ManagedModelUsageTerm(
        component: "Gemma 3 text encoder",
        license: "Gemma Terms of Use",
        summary: "The LTX 2.3 text-encoder companion is distributed under the Gemma Terms of Use and Gemma Prohibited Use Policy.",
        sourceRepoId: ltxGemma3TextEncoderRepoId,
        sourceRevision: ltxGemma3TextEncoderRevision,
        licenseURL: "https://ai.google.dev/gemma/terms"
    )


    private static let ltx25GemmaTextEncoderUsageTerm = ManagedModelUsageTerm(
        component: "Gemma 4 text encoder",
        license: "Apache License 2.0",
        summary: "The packed LTX 2.5 text encoder includes Gemma 4 weights distributed under the Apache License 2.0.",
        sourceRepoId: LTX25Resources.sourceRepository,
        sourceRevision: LTX25Resources.sourceRevision,
        licenseURL: "https://ai.google.dev/gemma/apache_2"
    )
}
