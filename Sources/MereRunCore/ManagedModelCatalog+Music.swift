import Foundation

extension ManagedModelCatalog {
    static let musicSpecs: [ManagedModelSpec] = [
        ManagedModelSpec(
            id: YuE2Resources.legacyVAEModelID, category: .music, installShape: .directoryRoot,
            hubFallback: HubFallbackConfig(repoId: YuE2Resources.legacyVAERepository, revision: YuE2Resources.legacyVAERevision,
                patterns: ["config.json", "model.safetensors", "LICENSE", "THIRD_PARTY_NOTICES.md", "licenses/*.txt"]),
            upstreamRepoId: YuE2Resources.legacyVAERepository, upstreamRevision: YuE2Resources.legacyVAERevision,
            usageRestriction: ManagedModelUsageRestriction(summary: "YuE2 benchmark decoder weights use CC BY-NC 4.0.", terms: [
                ManagedModelUsageTerm(component: "YuE2 legacy VAE weights", license: "CC BY-NC 4.0",
                    summary: "Attribution and noncommercial use are required by the pinned weight license.",
                    sourceRepoId: YuE2Resources.legacyVAERepository, sourceRevision: YuE2Resources.legacyVAERevision,
                    licenseURL: "https://huggingface.co/m-a-p/YuE2-Vae-legacy/blob/\(YuE2Resources.legacyVAERevision)/LICENSE")]),
            validationKind: .yue2VAE, runtimeAutoDownloadAllowed: false, estimatedDownloadBytes: 1_100_000_000,
            defaultCLICommands: ["music yue2 decode"],
            manifestTemplate: .init(
                engine: .yue2,
                family: .music,
                tier: .latest,
                variant: .standard,
                precision: .fp32,
                supports: []
            ),
            capability: .init(
                "YuE2 benchmark decoder",
                "Decoder-only companion for replaying saved YuE2 latents with the upstream benchmark VAE.",
                minimum: 8,
                recommended: 16
            )
        ),
        ManagedModelSpec(
            id: SheetSage2Resources.modelID, category: .music, installShape: .structuredRoot,
            hubFallback: HubFallbackConfig(repoId: SheetSage2Resources.repository, revision: SheetSage2Resources.revision,
                patterns: ["config.json", "model.safetensors", "LICENSE", "THIRD_PARTY_NOTICES.md"]),
            mountedHubFallbacks: [MountedHubFallbackConfig(destinationPath: "mert2", hubFallback: HubFallbackConfig(
                repoId: SheetSage2Resources.parentRepository, revision: SheetSage2Resources.parentRevision,
                patterns: ["config.json", "model.safetensors", "LICENSE", "THIRD_PARTY_NOTICES.md"]))],
            upstreamRepoId: SheetSage2Resources.repository, upstreamRevision: SheetSage2Resources.revision,
            usageRestriction: ManagedModelUsageRestriction(summary: "SheetSage2 and MERT2 weights use CC BY-NC 4.0.", terms: [
                ManagedModelUsageTerm(component: "SheetSage2 and MERT2 weights", license: "CC BY-NC 4.0",
                    summary: "Attribution and noncommercial use are required.", sourceRepoId: SheetSage2Resources.repository,
                    sourceRevision: SheetSage2Resources.revision,
                    licenseURL: "https://huggingface.co/m-a-p/SheetSage2/blob/\(SheetSage2Resources.revision)/LICENSE")]),
            validationKind: .sheetSage2, runtimeAutoDownloadAllowed: false, estimatedDownloadBytes: 2_759_000_000,
            defaultCLICommands: ["music yue2 transcribe"],
            manifestTemplate: .init(
                engine: .sheetSage2,
                family: .music,
                tier: .latest,
                variant: .standard,
                precision: .fp32,
                supports: [.musicTranscription]
            ),
            capability: .init(
                "SheetSage2",
                "Experimental native MERT2 and BART audio-to-score transcription. Released-weight comparisons and bounded transcription checks passed on an M5 Max; broader recording accuracy remains unqualified.",
                minimum: 16,
                recommended: 24
            )
        ),
        ManagedModelSpec(
            id: YuE2Resources.modelID,
            category: .music,
            installShape: .structuredRoot,
            hubFallback: HubFallbackConfig(
                repoId: YuE2Resources.repository, revision: YuE2Resources.revision,
                patterns: YuE2Resources.snapshotPatterns
            ),
            mountedHubFallbacks: [MountedHubFallbackConfig(
                destinationPath: "vae",
                hubFallback: HubFallbackConfig(
                    repoId: YuE2Resources.vaeRepository, revision: YuE2Resources.vaeRevision,
                    patterns: YuE2Resources.vaePatterns
                )
            )],
            upstreamRepoId: YuE2Resources.repository,
            upstreamRevision: YuE2Resources.revision,
            usageRestriction: ManagedModelUsageRestriction(
                summary: "YuE2 weights use CC BY-NC 4.0 with additional individual creator permissions published upstream; company commercial use needs separate authorization.",
                terms: [
                    ManagedModelUsageTerm(
                        component: "YuE2-3B weights", license: "CC BY-NC 4.0",
                        summary: "The base weight license requires attribution and noncommercial use; upstream separately permits individual creator output monetization.",
                        sourceRepoId: YuE2Resources.repository, sourceRevision: YuE2Resources.revision,
                        licenseURL: "https://github.com/multimodal-art-projection/YuE/blob/\(YuE2Resources.sourceRevision)/MODEL_LICENSE"
                    ),
                    ManagedModelUsageTerm(
                        component: "YuE2 VAE weights", license: "CC BY-NC 4.0",
                        summary: "The base weight license requires attribution and noncommercial use; upstream separately permits individual creator output monetization.",
                        sourceRepoId: YuE2Resources.vaeRepository, sourceRevision: YuE2Resources.vaeRevision,
                        licenseURL: "https://github.com/multimodal-art-projection/YuE/blob/\(YuE2Resources.sourceRevision)/MODEL_LICENSE"
                    ),
                ]
            ),
            validationKind: .yue2,
            runtimeAutoDownloadAllowed: false,
            estimatedDownloadBytes: YuE2Resources.estimatedDownloadBytes,
            defaultCLICommands: ["music generate", "music yue2 decode"],
            manifestTemplate: .init(
                engine: .yue2,
                family: .music,
                tier: .latest,
                variant: .standard,
                precision: .bf16,
                defaults: .init(steps: 32, cfg: 1.0),
                supports: [.musicGeneration]
            ),
            capability: .init(
                "YuE2",
                "Experimental native Swift/MLX song generation with ABC score planning and 48 kHz stereo decoding. Bounded checkpoint generation is verified; broader quality qualification is pending.",
                minimum: 24,
                recommended: 32
            )
        ),
        ManagedModelSpec(
            id: ManagedModelID.aceStep.rawValue,
            category: .music,
            installShape: .structuredRoot,
            hubFallback: HubFallbackConfig(
                repoId: "ACE-Step/Ace-Step1.5",
                revision: aceStepSharedRevision,
                patterns: [
                    "config.json",
                    "acestep-v15-turbo/*",
                    "acestep-5Hz-lm-1.7B/*",
                    "Qwen3-Embedding-0.6B/*",
                    "vae/*",
                ]
            ),
            upstreamRepoId: "ACE-Step/Ace-Step1.5",
            upstreamRevision: aceStepSharedRevision,
            validationKind: .aceStep,
            normalizationKind: .musicACEStep,
            estimatedDownloadBytes: 10_092_095_357,
            defaultCLICommands: ["music generate", "music analyze", "music train-adapter", "music serve"],
            manifestTemplate: .init(
                engine: .aceStep,
                family: .music,
                tier: .latest,
                variant: .standard,
                precision: .bf16,
                defaults: .init(steps: 8, cfg: 1.0),
                supports: [.musicGeneration],
                upstream: .spec
            ),
            capability: .init(
                "ACE-Step 1.5 Turbo",
                "Generates music from text prompts with the ACE-Step model stack.",
                minimum: 24,
                recommended: 32
            )
        ),
        ManagedModelSpec(
            id: ModelResolver.ModelID.aceStepXLBase.rawValue,
            category: .music,
            installShape: .structuredRoot,
            hubFallback: HubFallbackConfig(
                repoId: "ACE-Step/Ace-Step1.5",
                revision: aceStepSharedRevision,
                patterns: [
                    "Qwen3-Embedding-0.6B/*",
                    "vae/*",
                ]
            ),
            mountedHubFallbacks: [
                MountedHubFallbackConfig(
                    destinationPath: "acestep-v15-xl-base",
                    hubFallback: HubFallbackConfig(
                        repoId: "ACE-Step/acestep-v15-xl-base",
                        revision: aceStepXLBaseRevision,
                        patterns: [
                            "apg_guidance.py",
                            "config.json",
                            "configuration_acestep_v15.py",
                            "model*.safetensors",
                            "model.safetensors.index.json",
                            "modeling_acestep_v15_xl_base.py",
                            "silence_latent.pt",
                        ]
                    )
                ),
            ],
            upstreamRepoId: "ACE-Step/acestep-v15-xl-base",
            upstreamRevision: aceStepXLBaseRevision,
            validationKind: .aceStep,
            normalizationKind: .musicACEStep,
            estimatedDownloadBytes: 23 * 1_073_741_824,
            defaultCLICommands: ["music generate", "music analyze", "music train-adapter", "music serve"],
            manifestTemplate: .init(
                engine: .aceStep,
                family: .music,
                tier: .max,
                variant: .standard,
                precision: .bf16,
                defaults: .init(steps: 50, cfg: 7.0),
                supports: [.musicGeneration],
                upstream: .explicit("ACE-Step/acestep-v15-xl-base")
            ),
            capability: .init(
                "ACE-Step XL Base",
                "Runs the full ACE-Step 1.5 XL Base DiT with CFG and advanced source-audio tasks.",
                minimum: 32,
                recommended: 64
            )
        ),
        ManagedModelSpec(
            id: ModelResolver.ModelID.aceStepXLSFT.rawValue,
            category: .music,
            installShape: .structuredRoot,
            hubFallback: HubFallbackConfig(
                repoId: "ACE-Step/Ace-Step1.5",
                revision: aceStepSharedRevision,
                patterns: [
                    "Qwen3-Embedding-0.6B/*",
                    "vae/*",
                ]
            ),
            mountedHubFallbacks: [
                MountedHubFallbackConfig(
                    destinationPath: "acestep-v15-xl-sft",
                    hubFallback: HubFallbackConfig(
                        repoId: "ACE-Step/acestep-v15-xl-sft",
                        revision: aceStepXLSFTRevision,
                        patterns: [
                            "apg_guidance.py",
                            "config.json",
                            "configuration_acestep_v15.py",
                            "model*.safetensors",
                            "model.safetensors.index.json",
                            "modeling_acestep_v15_xl_base.py",
                            "silence_latent.pt",
                        ]
                    )
                ),
            ],
            upstreamRepoId: "ACE-Step/acestep-v15-xl-sft",
            upstreamRevision: aceStepXLSFTRevision,
            validationKind: .aceStep,
            normalizationKind: .musicACEStep,
            estimatedDownloadBytes: 23 * 1_073_741_824,
            defaultCLICommands: ["music generate", "music analyze", "music train-adapter", "music serve"],
            manifestTemplate: .init(
                engine: .aceStep,
                family: .music,
                tier: .max,
                variant: .standard,
                precision: .bf16,
                defaults: .init(steps: 50, cfg: 7.0),
                supports: [.musicGeneration],
                upstream: .explicit("ACE-Step/acestep-v15-xl-sft")
            ),
            capability: .init(
                "ACE-Step XL SFT",
                "Runs the full ACE-Step 1.5 XL supervised checkpoint with CFG for highest-fidelity standard generation.",
                minimum: 32,
                recommended: 64
            )
        ),
        ManagedModelSpec(
            id: ModelResolver.ModelID.aceStepXLTurbo.rawValue,
            category: .music,
            installShape: .structuredRoot,
            hubFallback: HubFallbackConfig(
                repoId: "ACE-Step/Ace-Step1.5",
                revision: aceStepSharedRevision,
                patterns: [
                    "Qwen3-Embedding-0.6B/*",
                    "vae/*",
                ]
            ),
            mountedHubFallbacks: [
                MountedHubFallbackConfig(
                    destinationPath: "acestep-v15-xl-turbo",
                    hubFallback: HubFallbackConfig(
                        repoId: "ACE-Step/acestep-v15-xl-turbo",
                        revision: aceStepXLTurboRevision,
                        patterns: [
                            "config.json",
                            "configuration_acestep_v15.py",
                            "model*.safetensors",
                            "model.safetensors.index.json",
                            "modeling_acestep_v15_xl_turbo.py",
                            "silence_latent.pt",
                        ]
                    )
                ),
            ],
            upstreamRepoId: "ACE-Step/acestep-v15-xl-turbo",
            upstreamRevision: aceStepXLTurboRevision,
            validationKind: .aceStep,
            normalizationKind: .musicACEStep,
            estimatedDownloadBytes: 23 * 1_073_741_824,
            defaultCLICommands: ["music generate", "music analyze", "music train-adapter", "music serve"],
            manifestTemplate: .init(
                engine: .aceStep,
                family: .music,
                tier: .turbo,
                variant: .distilled,
                precision: .bf16,
                defaults: .init(steps: 8, cfg: 1.0),
                supports: [.musicGeneration],
                upstream: .explicit("ACE-Step/acestep-v15-xl-turbo")
            ),
            capability: .init(
                "ACE-Step XL Turbo",
                "Generates higher-quality music with the ACE-Step 1.5 XL turbo DiT.",
                minimum: 24,
                recommended: 32
            )
        ),
        ManagedModelSpec(
            id: ModelResolver.ModelID.aceStepXLTurboLM4B.rawValue,
            category: .music,
            installShape: .structuredRoot,
            hubFallback: HubFallbackConfig(
                repoId: "ACE-Step/Ace-Step1.5",
                revision: aceStepSharedRevision,
                patterns: [
                    "Qwen3-Embedding-0.6B/*",
                    "vae/*",
                ]
            ),
            mountedHubFallbacks: [
                MountedHubFallbackConfig(
                    destinationPath: "acestep-v15-xl-turbo",
                    hubFallback: HubFallbackConfig(
                        repoId: "ACE-Step/acestep-v15-xl-turbo",
                        revision: aceStepXLTurboRevision,
                        patterns: [
                            "config.json",
                            "configuration_acestep_v15.py",
                            "model*.safetensors",
                            "model.safetensors.index.json",
                            "modeling_acestep_v15_xl_turbo.py",
                            "silence_latent.pt",
                        ]
                    )
                ),
                MountedHubFallbackConfig(
                    destinationPath: "acestep-5Hz-lm-4B",
                    hubFallback: HubFallbackConfig(
                        repoId: "ACE-Step/acestep-5Hz-lm-4B",
                        revision: aceStepLM4BRevision,
                        patterns: [
                            "*.json",
                            "*.safetensors",
                            "*.jinja",
                            "merges.txt",
                            "vocab.json",
                        ]
                    )
                ),
            ],
            upstreamRepoId: "ACE-Step/acestep-v15-xl-turbo + ACE-Step/acestep-5Hz-lm-4B",
            upstreamRevision: "\(aceStepXLTurboRevision)+\(aceStepLM4BRevision)",
            validationKind: .aceStep,
            normalizationKind: .musicACEStep,
            estimatedDownloadBytes: 32 * 1_073_741_824,
            defaultCLICommands: ["music generate", "music analyze", "music train-adapter", "music serve"],
            manifestTemplate: .init(
                engine: .aceStep,
                family: .music,
                tier: .turbo,
                variant: .distilled,
                precision: .bf16,
                defaults: .init(steps: 8, cfg: 1.0),
                supports: [.musicGeneration],
                upstream: .explicit("ACE-Step/acestep-v15-xl-turbo")
            ),
            capability: .init(
                "ACE-Step XL Turbo + 4B LM",
                "Adds the optional 4B 5Hz LM to the ACE-Step 1.5 XL turbo stack.",
                minimum: 32,
                recommended: 64
            )
        ),
        ManagedModelSpec(
            id: ModelResolver.ModelID.aceStepLM17B.rawValue,
            category: .music,
            installShape: .structuredRoot,
            hubFallback: HubFallbackConfig(
                repoId: "ACE-Step/Ace-Step1.5",
                revision: aceStepSharedRevision,
                patterns: [
                    "acestep-5Hz-lm-1.7B/*",
                ]
            ),
            upstreamRepoId: "ACE-Step/Ace-Step1.5",
            upstreamRevision: aceStepSharedRevision,
            validationKind: .aceStepLM,
            normalizationKind: .musicACEStepLM,
            estimatedDownloadBytes: 4 * 1_073_741_824,
            defaultCLICommands: ["music generate", "music analyze", "music serve"],
            manifestTemplate: .init(
                engine: .aceStep,
                family: .music,
                tier: .latest,
                variant: .standard,
                precision: .bf16,
                supports: [.musicGeneration],
                upstream: .spec
            ),
            capability: .init(
                "ACE-Step 1.7B planner",
                "Provides the upstream-default 5 Hz language model independently of the ACE-Step DiT checkpoint.",
                minimum: 16,
                recommended: 24
            )
        ),
        ManagedModelSpec(
            id: ModelResolver.ModelID.aceStepLM4B.rawValue,
            category: .music,
            installShape: .structuredRoot,
            hubFallback: HubFallbackConfig(
                repoId: "ACE-Step/acestep-5Hz-lm-4B",
                revision: aceStepLM4BRevision,
                patterns: [
                    "*.json",
                    "*.safetensors",
                    "*.jinja",
                    "merges.txt",
                    "vocab.json",
                ]
            ),
            upstreamRepoId: "ACE-Step/acestep-5Hz-lm-4B",
            upstreamRevision: aceStepLM4BRevision,
            validationKind: .aceStepLM,
            normalizationKind: .musicACEStepLM,
            estimatedDownloadBytes: 9 * 1_073_741_824,
            defaultCLICommands: ["music generate", "music analyze", "music serve"],
            manifestTemplate: .init(
                engine: .aceStep,
                family: .music,
                tier: .max,
                variant: .standard,
                precision: .bf16,
                supports: [.musicGeneration],
                upstream: .spec
            ),
            capability: .init(
                "ACE-Step 4B planner",
                "Provides the optional 4B 5 Hz language model independently of the ACE-Step DiT checkpoint.",
                minimum: 24,
                recommended: 32
            )
        ),
        ManagedModelSpec(
            id: ModelResolver.ModelID.miniMaxMusic3.rawValue,
            category: .music,
            installShape: .structuredRoot,
            hubFallback: HubFallbackConfig(
                repoId: MiniMaxMusic3Resources.repository,
                revision: MiniMaxMusic3Resources.revision,
                patterns: [
                    "LICENSE",
                    "README.md",
                    "config.json",
                    "modular_model_index.json",
                    "condition_encoder/*",
                    "language_model/*",
                    "rvq_depth_decoder/*",
                    "scheduler/*",
                    "tokenizer/*",
                    "transformer/*",
                    "vocoder/*",
                ]
            ),
            upstreamRepoId: MiniMaxMusic3Resources.repository,
            upstreamRevision: MiniMaxMusic3Resources.revision,
            usageRestriction: usageRestriction(
                summary: "MiniMax Music 3 uses the custom MiniMax-Music3 Community License, including product attribution, revenue-threshold authorization, and hosted-generation safeguards.",
                component: "MiniMax Music 3 weights",
                license: "MiniMax-Music3 Community License",
                sourceRepoId: MiniMaxMusic3Resources.repository,
                sourceRevision: MiniMaxMusic3Resources.revision,
                licenseURL: "https://huggingface.co/MiniMaxAI/MiniMax-Music3/blob/\(MiniMaxMusic3Resources.revision)/LICENSE"
            ),
            validationKind: .miniMaxMusic3,
            runtimeAutoDownloadAllowed: false,
            estimatedDownloadBytes: MiniMaxMusic3Resources.estimatedDownloadBytes,
            defaultCLICommands: ["music generate", "music serve"],
            manifestTemplate: .init(
                engine: .miniMaxMusic3,
                family: .music,
                tier: .max,
                variant: .standard,
                precision: .bf16,
                defaults: .init(steps: 30, cfg: 1.7),
                supports: [.musicGeneration]
            ),
            capability: .init(
                "MiniMax Music 3",
                "Generates complete lyric-driven 44.1 kHz stereo songs with the native staged Swift/MLX runtime.",
                minimum: 32,
                recommended: 64
            )
        ),
        ManagedModelSpec(
            id: ModelResolver.ModelID.magentaRT2Small.rawValue,
            category: .music,
            installShape: .structuredRoot,
            hubFallback: HubFallbackConfig(
                repoId: magentaRT2UpstreamRepoId,
                revision: magentaRT2UpstreamRevision,
                patterns: [
                    "models/mrt2_small/mrt2_small.mlxfn",
                    "models/mrt2_small/mrt2_small_state.safetensors",
                ] + magentaRT2ResourcePatterns
            ),
            upstreamRepoId: magentaRT2UpstreamRepoId,
            upstreamRevision: magentaRT2UpstreamRevision,
            validationKind: .magentaRT2,
            estimatedDownloadBytes: 1_840_072_891,
            defaultCLICommands: ["music generate", "music realtime"],
            manifestTemplate: .init(
                engine: .magentaRT2,
                family: .music,
                tier: .small,
                variant: .standard,
                precision: .unknown,
                defaults: .init(steps: 100, cfg: 3.0),
                supports: [.musicGeneration]
            ),
            capability: .init(
                "Magenta RealTime 2 small",
                "Streams controllable Magenta RT2 music on Apple Silicon with the 230M model.",
                minimum: 8,
                recommended: 16
            )
        ),
        ManagedModelSpec(
            id: ModelResolver.ModelID.magentaRT2Base.rawValue,
            category: .music,
            installShape: .structuredRoot,
            hubFallback: HubFallbackConfig(
                repoId: magentaRT2UpstreamRepoId,
                revision: magentaRT2UpstreamRevision,
                patterns: [
                    "models/mrt2_base/mrt2_base.mlxfn",
                    "models/mrt2_base/mrt2_base_state.safetensors",
                ] + magentaRT2ResourcePatterns
            ),
            upstreamRepoId: magentaRT2UpstreamRepoId,
            upstreamRevision: magentaRT2UpstreamRevision,
            validationKind: .magentaRT2,
            estimatedDownloadBytes: 4_164_096_058,
            defaultCLICommands: ["music generate", "music realtime"],
            manifestTemplate: .init(
                engine: .magentaRT2,
                family: .music,
                tier: .base,
                variant: .standard,
                precision: .unknown,
                defaults: .init(steps: 100, cfg: 3.0),
                supports: [.musicGeneration]
            ),
            capability: .init(
                "Magenta RealTime 2 base",
                "Streams higher-quality Magenta RT2 music on Pro/Max-class Apple Silicon.",
                minimum: 32,
                recommended: 64
            )
        ),
        ManagedModelSpec(
            id: MagentaRT3Resources.modelID,
            category: .music,
            installShape: .structuredRoot,
            hubFallback: HubFallbackConfig(
                repoId: MagentaRT3Resources.repository,
                revision: MagentaRT3Resources.revision,
                patterns: MagentaRT3Resources.requiredPaths + ["README.md"]
            ),
            upstreamRepoId: MagentaRT3Resources.repository,
            upstreamRevision: MagentaRT3Resources.revision,
            usageRestriction: ManagedModelUsageRestriction(
                summary: "Magenta RealTime 3 weights require CC BY 4.0 attribution.",
                terms: [
                    ManagedModelUsageTerm(
                        component: "Magenta RealTime 3 weights", license: "CC BY 4.0",
                        summary: "Attribute Google DeepMind and follow Google's published model terms.",
                        sourceRepoId: MagentaRT3Resources.repository, sourceRevision: MagentaRT3Resources.revision,
                        licenseURL: "https://huggingface.co/google/magenta-realtime-3/blob/main/README.md"
                    )
                ]
            ),
            validationKind: .magentaRT3,
            runtimeAutoDownloadAllowed: false,
            estimatedDownloadBytes: 3_800_000_000,
            defaultCLICommands: ["music accompany"],
            manifestTemplate: .init(
                engine: .magentaRT3,
                family: .music,
                tier: .base,
                variant: .standard,
                precision: .unknown,
                supports: [.musicAccompaniment],
                upstream: .spec
            ),
            capability: .init(
                "Magenta RealTime 3",
                "Local audio-to-audio accompaniment with style, instrument roles, and live audio input.",
                minimum: 16,
                recommended: 32
            )
        ),
        ManagedModelSpec(
            id: ModelResolver.ModelID.muScriptorSmall.rawValue,
            category: .music,
            installShape: .directoryRoot,
            hubFallback: HubFallbackConfig(
                repoId: "MuScriptor/muscriptor-small",
                revision: "8c127f603b807520fa465c838e9bfee8a91ada4e",
                patterns: ["LICENSE*", "README.md", "config.json", "model.safetensors"]
            ),
            upstreamRepoId: "MuScriptor/muscriptor-small",
            upstreamRevision: "8c127f603b807520fa465c838e9bfee8a91ada4e",
            usageRestriction: muScriptorUsageRestriction(
                sourceRepoId: "MuScriptor/muscriptor-small",
                sourceRevision: "8c127f603b807520fa465c838e9bfee8a91ada4e"
            ),
            validationKind: .muScriptor,
            runtimeAutoDownloadAllowed: false,
            estimatedDownloadBytes: 412_000_000,
            defaultCLICommands: ["music transcribe"],
            manifestTemplate: .init(
                engine: .muScriptor,
                family: .music,
                tier: .small,
                variant: .standard,
                precision: .fp32,
                supports: [.musicTranscription],
                upstream: .spec
            ),
            capability: .init(
                "MuScriptor small",
                "Transcribes full music mixes into instrument-separated MIDI with the 103M MuScriptor model.",
                minimum: 8,
                recommended: 16
            )
        ),
        ManagedModelSpec(
            id: ModelResolver.ModelID.muScriptorMedium.rawValue,
            category: .music,
            installShape: .directoryRoot,
            hubFallback: HubFallbackConfig(
                repoId: "MuScriptor/muscriptor-medium",
                revision: "f32236969308476e01fd3aae67357de5feb05a2d",
                patterns: ["LICENSE*", "README.md", "config.json", "model.safetensors"]
            ),
            upstreamRepoId: "MuScriptor/muscriptor-medium",
            upstreamRevision: "f32236969308476e01fd3aae67357de5feb05a2d",
            usageRestriction: muScriptorUsageRestriction(
                sourceRepoId: "MuScriptor/muscriptor-medium",
                sourceRevision: "f32236969308476e01fd3aae67357de5feb05a2d"
            ),
            validationKind: .muScriptor,
            runtimeAutoDownloadAllowed: false,
            estimatedDownloadBytes: 1_230_000_000,
            defaultCLICommands: ["music transcribe"],
            manifestTemplate: .init(
                engine: .muScriptor,
                family: .music,
                tier: .base,
                variant: .standard,
                precision: .fp32,
                supports: [.musicTranscription],
                upstream: .spec
            ),
            capability: .init(
                "MuScriptor medium",
                "Transcribes full music mixes with the default 307M MuScriptor quality/speed trade-off.",
                minimum: 16,
                recommended: 24
            )
        ),
        ManagedModelSpec(
            id: ModelResolver.ModelID.muScriptorLarge.rawValue,
            category: .music,
            installShape: .directoryRoot,
            hubFallback: HubFallbackConfig(
                repoId: "MuScriptor/muscriptor-large",
                revision: "8809fdfbed2affa7ade94a7059e746e3880720e7",
                patterns: ["LICENSE*", "README.md", "config.json", "model.safetensors"]
            ),
            upstreamRepoId: "MuScriptor/muscriptor-large",
            upstreamRevision: "8809fdfbed2affa7ade94a7059e746e3880720e7",
            usageRestriction: muScriptorUsageRestriction(
                sourceRepoId: "MuScriptor/muscriptor-large",
                sourceRevision: "8809fdfbed2affa7ade94a7059e746e3880720e7"
            ),
            validationKind: .muScriptor,
            runtimeAutoDownloadAllowed: false,
            estimatedDownloadBytes: 5_620_000_000,
            defaultCLICommands: ["music transcribe"],
            manifestTemplate: .init(
                engine: .muScriptor,
                family: .music,
                tier: .max,
                variant: .standard,
                precision: .fp32,
                supports: [.musicTranscription],
                upstream: .spec
            ),
            capability: .init(
                "MuScriptor large",
                "Runs the highest-accuracy 1.4B MuScriptor transcription checkpoint.",
                minimum: 32,
                recommended: 64
            )
        ),
        ManagedModelSpec(
            id: ModelResolver.ModelID.roFormerViperX1297.rawValue,
            category: .music,
            installShape: .directoryRoot,
            hubFallback: HubFallbackConfig(
                repoId: RoFormerResources.repository,
                revision: RoFormerResources.revision,
                patterns: [
                    "LICENSE",
                    "README.md",
                    "bs_roformer/vocals_viperx/config.yaml",
                    "bs_roformer/vocals_viperx/model.safetensors",
                ]
            ),
            upstreamRepoId: RoFormerResources.repository,
            upstreamRevision: RoFormerResources.revision,
            validationKind: .roFormer,
            estimatedDownloadBytes: 639_114_645,
            defaultCLICommands: ["music separate"],
            manifestTemplate: .init(
                engine: .roFormer,
                family: .music,
                tier: .small,
                variant: .standard,
                precision: .fp32,
                supports: [.musicSeparation]
            ),
            capability: .init(
                "ViperX vocal separation",
                "Separates vocals and instrumental audio locally with the native MLX BS-RoFormer runtime.",
                minimum: 8,
                recommended: 16
            )
        ),
        ManagedModelSpec(
            id: ModelResolver.ModelID.roFormerFourStem.rawValue,
            category: .music,
            installShape: .directoryRoot,
            hubFallback: HubFallbackConfig(
                repoId: RoFormerResources.repository,
                revision: RoFormerResources.revision,
                patterns: [
                    "LICENSE",
                    "README.md",
                    "bs_roformer/multistem/config.yaml",
                    "bs_roformer/multistem/model.safetensors",
                ]
            ),
            upstreamRepoId: RoFormerResources.repository,
            upstreamRevision: RoFormerResources.revision,
            validationKind: .roFormer,
            estimatedDownloadBytes: 526_973_074,
            defaultCLICommands: ["music separate"],
            manifestTemplate: .init(
                engine: .roFormer,
                family: .music,
                tier: .small,
                variant: .standard,
                precision: .fp32,
                supports: [.musicSeparation]
            ),
            capability: .init(
                "Four-stem BS-RoFormer",
                "Separates drums, bass, other, and vocals locally with native MLX inference.",
                minimum: 8,
                recommended: 16
            )
        ),
        ManagedModelSpec(
            id: ModelResolver.ModelID.melRoFormerDereverb.rawValue,
            category: .music,
            installShape: .directoryRoot,
            hubFallback: HubFallbackConfig(
                repoId: RoFormerResources.repository,
                revision: RoFormerResources.revision,
                patterns: [
                    "LICENSE",
                    "README.md",
                    "mel_band_roformer/dereverb/config.yaml",
                    "mel_band_roformer/dereverb/model.safetensors",
                ]
            ),
            upstreamRepoId: RoFormerResources.repository,
            upstreamRevision: RoFormerResources.revision,
            validationKind: .roFormer,
            estimatedDownloadBytes: 912_891_178,
            defaultCLICommands: ["music separate"],
            manifestTemplate: .init(
                engine: .roFormer,
                family: .music,
                tier: .small,
                variant: .standard,
                precision: .fp32,
                supports: [.musicSeparation]
            ),
            capability: .init(
                "MelBand RoFormer dereverb",
                "Removes room reverberation from stereo audio locally with native MLX inference.",
                minimum: 8,
                recommended: 16
            )
        ),
        ManagedModelSpec(
            id: ModelResolver.ModelID.melRoFormerDenoise.rawValue,
            category: .music,
            installShape: .directoryRoot,
            hubFallback: HubFallbackConfig(
                repoId: RoFormerResources.repository,
                revision: RoFormerResources.revision,
                patterns: [
                    "LICENSE",
                    "README.md",
                    "mel_band_roformer/denoise/config.yaml",
                    "mel_band_roformer/denoise/model.safetensors",
                ]
            ),
            upstreamRepoId: RoFormerResources.repository,
            upstreamRevision: RoFormerResources.revision,
            validationKind: .roFormer,
            estimatedDownloadBytes: 912_890_953,
            defaultCLICommands: ["music separate"],
            manifestTemplate: .init(
                engine: .roFormer,
                family: .music,
                tier: .small,
                variant: .standard,
                precision: .fp32,
                supports: [.musicSeparation]
            ),
            capability: .init(
                "MelBand RoFormer denoise",
                "Removes broadband noise from stereo audio locally with native MLX inference.",
                minimum: 8,
                recommended: 16
            )
        ),
        deformerSpec(
            profile: .small,
            tier: .small,
            title: "DeFormer-S 12-stem",
            summary: "Separates stereo music into 12 instrument-family stems locally with the 46M native MLX DeFormer-S model.",
            minimum: 8,
            recommended: 16
        ),
        deformerSpec(
            profile: .medium,
            tier: .base,
            title: "DeFormer-M 12-stem",
            summary: "Separates stereo music into 12 instrument-family stems locally with the 152.5M native MLX DeFormer-M model.",
            minimum: 16,
            recommended: 24
        ),
        deformerSpec(
            profile: .paper,
            tier: .base,
            title: "DeFormer (paper) 12-stem",
            summary: "Separates stereo music into 12 instrument-family stems locally with the 3-level 155.8M paper DeFormer checkpoint.",
            minimum: 16,
            recommended: 24
        ),
        deformerSpec(
            profile: .paperAdv,
            tier: .max,
            title: "DeFormer + adv (paper) 12-stem",
            summary: "Separates stereo music into 12 instrument-family stems locally with the adversarially fine-tuned 155.8M paper DeFormer checkpoint.",
            minimum: 16,
            recommended: 24
        ),
    ]

    private static let magentaRT2UpstreamRepoId = "google/magenta-realtime-2"

    private static let magentaRT2UpstreamRevision = "010aa0dcb0dfd27b24f0ad07b4dad63e8f9521cc"

    private static let aceStepSharedRevision = "19671f406d603126926c1b7e2adc169acbcade22"

    private static let aceStepXLBaseRevision = "220c1166efbdd9583eafcb12eb160594bbfcb241"

    private static let aceStepXLSFTRevision = "d06de46b4622f781cf07f4a013a67d591ca52819"

    private static let aceStepXLTurboRevision = "d4a0b288b83ebb7e25a8c0b32c573c22e134e8ee"

    private static let aceStepLM4BRevision = "0a3ec94b557aea7d508da38b31cfe7341f6ff737"

    private static let magentaRT2ResourcePatterns = [
        "resources/musiccoca/audio_preprocessor.tflite",
        "resources/musiccoca/mapper.tflite",
        "resources/musiccoca/music_encoder.tflite",
        "resources/musiccoca/pretrained_vector_quantizer.tflite",
        "resources/musiccoca/spm.model",
        "resources/musiccoca/text_encoder.tflite",
        "resources/spectrostream/decoder.safetensors",
        "resources/spectrostream/encoder.safetensors",
        "resources/spectrostream/quantizer.safetensors",
        "resources/spectrostream/spectrostream_encoder.mlxfn",
    ]

    private static func muScriptorUsageRestriction(
        sourceRepoId: String,
        sourceRevision: String
    ) -> ManagedModelUsageRestriction {
        usageRestriction(
            summary: "MuScriptor weights are licensed CC BY-NC 4.0 for non-commercial use.",
            license: "CC BY-NC 4.0",
            sourceRepoId: sourceRepoId,
            sourceRevision: sourceRevision,
            licenseURL: "https://creativecommons.org/licenses/by-nc/4.0/legalcode.en"
        )
    }

    private static func deformerSpec(
        profile: DeFormerModelProfile,
        tier: MereRunModelManifest.Tier,
        title: String,
        summary: String,
        minimum: Int,
        recommended: Int
    ) -> ManagedModelSpec {
        ManagedModelSpec(
            id: profile.modelID,
            category: .music,
            installShape: .directoryRoot,
            hubFallback: HubFallbackConfig(
                repoId: DeFormerResources.repository,
                revision: DeFormerResources.revision,
                patterns: [
                    "LICENSE",
                    "README.md",
                    "checksums.sha256",
                    profile.checkpointFilename,
                ]
            ),
            upstreamRepoId: DeFormerResources.repository,
            upstreamRevision: DeFormerResources.revision,
            usageRestriction: usageRestriction(
                summary: "DeFormer weights are licensed CC BY-NC 4.0 for non-commercial use.",
                component: "DeFormer weights",
                license: "CC BY-NC 4.0",
                sourceRepoId: DeFormerResources.repository,
                sourceRevision: DeFormerResources.revision,
                licenseURL: "https://huggingface.co/facebook/DeFormer/blob/\(DeFormerResources.revision)/LICENSE"
            ),
            validationKind: .deformer,
            runtimeAutoDownloadAllowed: false,
            estimatedDownloadBytes: profile.estimatedDownloadBytes,
            defaultCLICommands: ["music separate"],
            manifestTemplate: .init(
                engine: .deformer,
                family: .music,
                tier: tier,
                variant: .standard,
                precision: .fp32,
                supports: [.musicSeparation]
            ),
            capability: .init(
                title,
                summary,
                minimum: minimum,
                recommended: recommended
            )
        )
    }
}
