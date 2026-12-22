import Foundation

extension MereRunCapabilityCatalog {
    enum TextCodeFamily: String, MereRunFamilyID {
        case llamaGGUF = "llama-gguf"
    }

    enum TextEmbedFamily: String, MereRunFamilyID {
        case qwen3Embedding = "qwen3-embedding"
        case embeddingGemma2CoreML = "embeddinggemma2-coreml"
        case embeddingGemma2 = "embeddinggemma2"
        case pplxLate = "pplx-late"
        case pplxContext = "pplx-context"
    }

    enum TextAnonymizeFamily: String, MereRunFamilyID {
        case privacyFilter = "privacy-filter"
    }

    enum TextDecideFamily: String, MereRunFamilyID {
        case laya
        case clef
        case d1
        case nemotronDecision = "nemotron-decision"
    }

    enum TextExtractionFamily: String, MereRunFamilyID {
        case gliner25Decide = "gliner25-decide"
        case clairic
    }

    /// The code paths `text chat` runs. Where a runtime refuses images on its text-only
    /// checkpoints, the vision-capable ones are a family of their own.
    public struct TextChatFamily: MereRunFamilyID, CaseIterable, Hashable, Sendable, CustomStringConvertible {
        package enum Known: String, CaseIterable, Sendable {
            case gemma4
            case gemma4Unified = "gemma4-unified"
            case sovOmni = "sov-omni"
            case medGemma2E4B = "medgemma-2-e4b"
            case medGemma2A4B = "medgemma-2-26b-a4b"
            case diffusionGemma = "diffusion-gemma"
            case flint
            case nemoChonk = "nemochonk"
            case inkling2
            case inkling2Mini = "inkling2-mini"
            case inkling2MiniBase = "inkling2-mini-base"
            case kolibri
            case laguna
            case inkling
            case museGlimmer = "muse-glimmer"
            case nemotronBolt = "nemotron-bolt"
            case nemotronH = "nemotron-h"
            case nemotronOmni = "nemotron-omni"
            case lfm2
            case lfm2A2B = "lfm2-a2b-24b"
            case lfm2A1B = "lfm2-a1b"
            case lfm2VL = "lfm2-vl"
            case lfm3
            case lfm3VL = "lfm3-vl"
            case q35
            case q35VL = "q35-vl"
            case q38
            case qwen4
            case bonsai25
            case gguf
            case psi
        }

        package let known: Known

        public var rawValue: String { known.rawValue }
        public var description: String { String(describing: known) }

        public init?(rawValue: String) {
            guard let known = Known(rawValue: rawValue) else { return nil }
            self.init(known)
        }

        private init(_ known: Known) {
            self.known = known
        }

        public static let allCases = Known.allCases.map(Self.init)

        public static let gemma4 = Self(.gemma4)
        public static let gemma4Unified = Self(.gemma4Unified)
        public static let sovOmni = Self(.sovOmni)
        public static let medGemma2E4B = Self(.medGemma2E4B)
        public static let medGemma2A4B = Self(.medGemma2A4B)
        public static let diffusionGemma = Self(.diffusionGemma)
        public static let flint = Self(.flint)
        public static let nemoChonk = Self(.nemoChonk)
        public static let inkling2 = Self(.inkling2)
        public static let inkling2Mini = Self(.inkling2Mini)
        public static let inkling2MiniBase = Self(.inkling2MiniBase)
        public static let kolibri = Self(.kolibri)
        public static let laguna = Self(.laguna)
        public static let inkling = Self(.inkling)
        public static let museGlimmer = Self(.museGlimmer)
        public static let nemotronBolt = Self(.nemotronBolt)
        public static let nemotronH = Self(.nemotronH)
        public static let nemotronOmni = Self(.nemotronOmni)
        public static let lfm2 = Self(.lfm2)
        public static let lfm2A2B = Self(.lfm2A2B)
        /// The 8-bit LFM2.5 A1B mixture of experts: the one LFM2.5 runtime that loads text LoRA
        /// adapters.
        public static let lfm2A1B = Self(.lfm2A1B)
        public static let lfm2VL = Self(.lfm2VL)
        public static let lfm3 = Self(.lfm3)
        public static let lfm3VL = Self(.lfm3VL)
        public static let q35 = Self(.q35)
        public static let q35VL = Self(.q35VL)
        public static let q38 = Self(.q38)
        public static let qwen4 = Self(.qwen4)
        public static let bonsai25 = Self(.bonsai25)
        public static let gguf = Self(.gguf)
        public static let psi = Self(.psi)

        package var usesGemma4: Bool {
            [.gemma4, .gemma4Unified, .sovOmni, .medGemma2E4B, .medGemma2A4B].contains(self)
        }

        /// Accept exact current and previous chat IDs. Paths, repositories and non-chat IDs return nil.
        public init?(managedModel id: String) {
            let id = textChatRouting.catalogModelID(id)
            guard let family = textChatRouting.families.first(where: { $0.models.contains(id) }) else {
                return nil
            }
            self.init(rawValue: family.id)
        }
    }

    /// The trainers `text train-lora` runs.
    public enum TextTrainLoRAFamily: String, CaseIterable, Sendable, MereRunFamilyID {
        case gemma4
        case gemma4VLM = "gemma4-vlm"
        case inkling2Mini = "inkling2-mini"
        case lagunaXS = "laguna-xs"
        case inkling
        case lfm2A1B = "lfm2-a1b"
    }

    private static let inkling2MiniModels = [
        "vision-chat-inkling-2-mini", "vision-chat-inkling-2-mini-official", "vision-chat-inkling-2-mini-q8-head"
    ]

    static let textChatRouting = MereRunCapabilityRouting(
        modelFlags: ["--model"],
        defaultModels: [
            .init(
                whenAny: [.init(flag: "--audio")],
                models: ["omni-chat-sov-omni-1-mini-mixed", "text-chat-gemma4-12b-4bit", "text-chat-gemma4-e4b-bf16"],
                platforms: ["macos"]
            ),
            // The CLI picks by unified memory: Gemma 4 12B 4-bit where it fits, else Nano.
            .init(models: ["text-chat-gemma4-12b-4bit", "text-chat-gemma4-e4b-bf16"], platforms: ["macos"]),
            // Linux tries Qwen3.6 A3B first (GGUF on CUDA, MLX otherwise), then the same Gemma 4 steps.
            .init(
                models: [
                    "text-chat-qwen36-35b-a3b-ud-q4-k-m-gguf", "text-chat-qwen36-35b-a3b-optiq-4bit", "text-chat-gemma4-12b-4bit", "text-chat-gemma4-e4b-bf16"
                ],
                platforms: ["linux"]
            )
        ],
        families: [
            .init(
                TextChatFamily.gemma4,
                title: "Gemma 4",
                models: [
                    "text-chat-gemma4", "text-chat-gemma4-26b-a4b-nvfp4", "text-chat-gemma4-12b", "text-chat-gemma4-12b-4bit",
                    "text-chat-gemma4-e4b-bf16", "text-chat-gemma4-31b-bf16", "text-chat-gemma4-26b-a4b-bf16"
                ]
            ),
            .init(TextChatFamily.gemma4Unified, title: "Gemma 4 12B vision", models: ["vision-chat-gemma4-12b"]),
            .init(
                TextChatFamily.sovOmni, title: "Salesforce SOV-Omni-1-Mini",
                models: ["omni-chat-sov-omni-1-mini", "omni-chat-sov-omni-1-mini-mixed"]
            ),
            .init(TextChatFamily.medGemma2E4B, title: "MedGemma 2 E4B", models: ["vision-chat-medgemma-2-e4b-4bit"]),
            .init(TextChatFamily.medGemma2A4B, title: "MedGemma 2 26B-A4B", models: ["vision-chat-medgemma-2-26b-a4b-4bit"]),
            .init(TextChatFamily.diffusionGemma, title: "DiffusionGemma", models: ["text-chat-diffusiongemma-26b-optiq-4bit"]),
            .init(TextChatFamily.inkling2, title: "Inkling 2 Small", models: ["vision-chat-inkling-2-small"]),
            .init(TextChatFamily.inkling2MiniBase, title: "Inkling 2 Mini Base", models: ["vision-chat-inkling-2-mini-base"]),
            .init(TextChatFamily.inkling2Mini, title: "Inkling 2 Mini", models: inkling2MiniModels),
            .init(TextChatFamily.nemoChonk, title: "NemoChonk Nano Preview", models: ["vision-chat-nemochonk-nano-95b-a7b"]),
            .init(TextChatFamily.flint, title: "Recursive Flint", models: ["text-chat-flint-4bit", "text-chat-flint-bf16"]),
            .init(TextChatFamily.kolibri, title: "Kolibri 1", models: [], localCheckpointOnly: true),
            .init(TextChatFamily.laguna, title: "Laguna", models: ["text-chat-laguna-s-2-1", "text-chat-laguna-xs-2-1"]),
            .init(TextChatFamily.inkling, title: "Inkling-Small", models: ["text-chat-inkling-small"]),
            .init(TextChatFamily.museGlimmer, title: "Muse Glimmer", models: ["vision-chat-muse-glimmer-30b", "vision-chat-muse-glimmer-1.5-30b-int4"]),
            .init(TextChatFamily.nemotronBolt, title: "Nemotron 3.5 Bolt", models: ["vision-chat-nemotron-35-bolt-24gb"]),
            .init(TextChatFamily.nemotronH, title: "Nemotron 3.5 Lightning", models: ["text-chat-nemotron-35-lightning"]),
            .init(
                TextChatFamily.nemotronOmni, title: "Nemotron 3 Nano Omni", models: ["omni-chat-nemotron3-nano-30b-a3b-bf16"]
            ),
            .init(
                TextChatFamily.lfm2,
                title: "LFM2.5",
                models: [
                    "text-chat-lfm25-a1b-bf16", "text-chat-lfm25-1.2b-bf16", "text-chat-lfm25-1.2b-qad-4bit",
                    "text-chat-lfm25-2.6b-4bit", "text-chat-lfm25-2.6b-qad-4bit", "text-chat-lfm25-2.6b-bf16"
                ]
            ),
            .init(TextChatFamily.lfm2A2B, title: "LFM2.5 24B-A2B", models: ["text-chat-lfm25-24b-a2b-bf16"]),
            .init(TextChatFamily.lfm2A1B, title: "LFM2.5 A1B 8-bit", models: ["text-chat-lfm25-a1b-8bit"]),
            .init(TextChatFamily.lfm2VL, title: "LFM2.5-VL", models: ["vision-chat-lfm25-3b-8bit", "vision-chat-lfm25-3b-bf16"]),
            .init(TextChatFamily.lfm3, title: "LFM3", models: ["text-chat-lfm3-1.7b-qad-4bit"]),
            .init(TextChatFamily.lfm3VL, title: "LFM3-VL", models: ["vision-chat-lfm3-2b-qad-4bit"]),
            // Checkpoints whose config carries no vision tower.
            .init(
                TextChatFamily.q35,
                title: "Qwen3.6 text",
                models: [
                    "text-chat-qwen36-35b-a3b-optiq-4bit", "text-agent-ornith-9b", "text-agent-ornith-35b-mlx-6bit",
                    "text-agent-ornith-35b-mlx-8bit", "text-agent-ornith-35b-mlx"
                ]
            ),
            // A vision tower in the checkpoint's config, or in the vision companion it installs.
            .init(
                TextChatFamily.q35VL,
                title: "Qwen3.6 vision",
                models: [
                    "text-chat-bonsai-27b-1bit", "text-chat-bonsai-27b-2bit", "text-chat-bonsai-2-27b-2bit",
                    "text-chat-bonsai-2-2b-2bit", "text-chat-bonsai-2-4b-2bit", "text-chat-bonsai-2-9b-2bit",
                    "text-agent-ornith-35b-mlx-4bit", "vision-chat-ornith-35b"
                ]
            ),
            .init(
                TextChatFamily.q38,
                title: "Qwen3.8",
                models: [
                    "vision-chat-q38-27b", "vision-chat-q38-27b-4bit", "vision-chat-q38-flash-next-mixed",
                    "vision-chat-q38-flash-next-3bit", "vision-chat-q38-flash-next-3bit-native-ple",
                    "vision-chat-q38-flash-next-4bit"
                ]
            ),
            .init(TextChatFamily.qwen4, title: "Qwen4", models: ["vision-chat-qwen4-35b-4bit"]),
            .init(TextChatFamily.bonsai25, title: "Bonsai 2.5", models: ["text-chat-bonsai-2-5-27b-2bit"]),
            .init(TextChatFamily.gguf, title: "llama.cpp GGUF", models: ["text-chat-qwen36-35b-a3b-ud-q4-k-m-gguf"]),
            .init(TextChatFamily.psi, title: "GLM-4.7-Flash", models: ["text-chat-glm-4.7-flash"])
        ],
        excludedModels: .models(
            ["text-agent-deepseek-v4-flash"],
            reason: "DeepSeek V4 Flash runs on its llama.cpp server; use `api serve` or `agent start`."
        )
        .and(["text-chat-mebot"], reason: "MeBot chat runs only through `api serve`.")
        .and(
            ["text-encoder-ltx-gemma3-12b-4bit"],
            reason: "It is the LTX video text encoder that video generation loads, not a chat model."
        )
        .and(
            ["text-chat-gemma4-12b-mtp"],
            reason: "It is the drafter Gemma 4 12B loads itself; pass `--model text-chat-gemma4-12b-4bit`."
        )
        .and(
            ["text-chat-laguna-s-2-1-dflash"],
            reason: "It is the drafter Laguna S 2.1 loads itself; pass `--model text-chat-laguna-s-2-1`."
        )
        .and(
            ["vision-chat-muse-glimmer-30b-assistant", "vision-chat-muse-glimmer-30b-dflash2"],
            reason: "It is a drafter Muse Glimmer loads itself; pass `--model vision-chat-muse-glimmer-30b`."
        )
        .and(
            ["text-chat-nemotron-35-lightning-dspark"],
            reason: "It is the drafter Nemotron 3.5 Lightning loads itself; pass `--model text-chat-nemotron-35-lightning`."
        )
        .and(
            ["text-chat-lfm25-a1b-dspark", "text-chat-lfm25-1.2b-dspark", "text-chat-lfm25-2.6b-dspark", "vision-chat-lfm25-3b-dspark"],
            reason: "It is a drafter its LFM2.5 BF16 model loads itself; pass that model."
        )
        .and(
            ["text-agent-ornith-35b-mtp"],
            reason: "It is the multi-token-prediction head the Ornith 1.5 35B MLX models load themselves; pass one of them."
        )
    )

    static let textTrainLoRARouting = MereRunCapabilityRouting(
        modelFlags: ["--model"],
        defaultModels: [.always("text-chat-gemma4-12b-4bit")],
        families: [
            .init(
                TextTrainLoRAFamily.gemma4,
                title: "Gemma 4",
                models: [
                    "text-chat-gemma4", "text-chat-gemma4-26b-a4b-nvfp4", "text-chat-gemma4-12b", "text-chat-gemma4-12b-4bit",
                    "text-chat-gemma4-e4b-bf16", "text-chat-gemma4-31b-bf16", "text-chat-gemma4-26b-a4b-bf16"
                ]
            ),
            .init(TextTrainLoRAFamily.gemma4VLM, title: "Gemma 4 12B vision", models: ["vision-chat-gemma4-12b"]),
            .init(TextTrainLoRAFamily.lagunaXS, title: "Laguna XS 2.1", models: ["text-chat-laguna-xs-2-1"]),
            .init(TextTrainLoRAFamily.inkling2Mini, title: "Inkling 2 Mini", models: inkling2MiniModels),
            .init(TextTrainLoRAFamily.inkling, title: "Inkling-Small", models: ["text-chat-inkling-small"]),
            .init(TextTrainLoRAFamily.lfm2A1B, title: "LFM2.5 A1B 8-bit", models: ["text-chat-lfm25-a1b-8bit"])
        ],
        excludedModels: .models(
            ["text-chat-laguna-s-2-1"],
            reason: "Only Laguna XS 2.1 has a LoRA trainer; pass `--model text-chat-laguna-xs-2-1`."
        )
        .and(
            ["text-chat-gemma4-12b-mtp"],
            reason: "It is the drafter Gemma 4 12B loads, not a base model; train `text-chat-gemma4-12b-4bit`."
        )
    )

    static let textCodeRouting = MereRunCapabilityRouting(
        modelFlags: ["--model"],
        defaultModels: [.always("text-code-qwen3-coder-next-q4-k-m")],
        families: [
            .init(
                TextCodeFamily.llamaGGUF,
                title: "llama.cpp GGUF",
                models: ["text-code-qwen3-coder-next-q4-k-m", "text-code-north-mini", "text-agent-ornith-35b", "text-agent-qwen35-9b"]
            )
        ]
    )

    static let textEmbedRouting = MereRunCapabilityRouting(
        modelFlags: ["--model"],
        defaultModels: [.always("text-embed-qwen3-0.6b")],
        families: [
            .init(TextEmbedFamily.qwen3Embedding, title: "Qwen3 Embedding", models: ["text-embed-qwen3-0.6b"]),
            .init(TextEmbedFamily.embeddingGemma2, title: "EmbeddingGemma 2", models: ["text-embed-embeddinggemma2"]),
            .init(TextEmbedFamily.embeddingGemma2CoreML, title: "EmbeddingGemma 2 Core ML", models: ["text-embed-embeddinggemma2-coreml"]),
            .init(TextEmbedFamily.pplxLate, title: "PPLX v2 Late", models: ["text-embed-pplx-v2-late-0.6b", "text-embed-pplx-v2-late-9b", "text-embed-pplx-v2-late-9b-mixed-4bit"]),
            .init(TextEmbedFamily.pplxContext, title: "PPLX v2 Context", models: ["text-embed-pplx-v2-context-9b-preview", "text-embed-pplx-v2-context-9b-preview-8bit"])
        ]
    )

    static let textAnonymizeRouting = MereRunCapabilityRouting(
        modelFlags: ["--model"],
        defaultModels: [.always("text-anonymize-privacy-filter")],
        families: [
            .init(TextAnonymizeFamily.privacyFilter, title: "Privacy Filter", models: ["text-anonymize-privacy-filter"])
        ]
    )

    /// Classification is limited to GLiNER2.5 Decide.
    static let textGLiNERRouting = MereRunCapabilityRouting(
        modelFlags: ["--model"],
        defaultModels: [.always("text-classify-gliner25-decide")],
        families: [
            .init(TextExtractionFamily.gliner25Decide, title: "GLiNER2.5 Decide", models: ["text-classify-gliner25-decide"])
        ]
    )

    static let textExtractionRouting = MereRunCapabilityRouting(
        modelFlags: ["--model"], defaultModels: [.always("text-classify-gliner25-decide")],
        families: [
            .init(TextExtractionFamily.gliner25Decide, title: "GLiNER2.5 Decide", models: ["text-classify-gliner25-decide"]),
            .init(TextExtractionFamily.clairic, title: "Clairic", models: ["text-extract-clairic-flash-bf16", "text-extract-clairic-bf16"])
        ]
    )

    static let textDecideRouting = MereRunCapabilityRouting(
        modelFlags: ["--model"],
        defaultModels: [.always("text-decide-laya")],
        families: [
            .init(
                TextDecideFamily.laya,
                title: "Laya",
                models: ["text-decide-laya", "text-decide-laya-multilingual", "text-decide-laya-typed-decisions"]
            ),
            .init(TextDecideFamily.nemotronDecision, title: "Nemotron Decision", models: ["text-decide-nemotron-3.5-8b-nvfp4"]),
            .init(TextDecideFamily.d1, title: "D1", models: ["text-decide-d1-3b-bf16", "text-decide-d1-omni-600m-fp32"]),
            .init(TextDecideFamily.clef, title: "Clef", models: ["text-decide-clef-4bit", "text-decide-clef-flash-4bit", "text-decide-clef-omni", "text-decide-clef-2", "text-decide-clef-2-4bit"])
        ]
    )
}
