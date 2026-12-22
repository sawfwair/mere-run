import ArgumentParser
import Foundation
import MereRunCore

struct GuideCommand: ParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "guide",
        abstract: "Read offline mere.run command cookbooks.",
        discussion: """
        Prints Markdown guidance for a command topic, or JSON when --json is set.

        Examples:
          mere.run guide --list
          mere.run guide --list-models
          mere.run guide --model image-flux2-klein-4b-bf16
          mere.run guide --list --markdown > guides.md
          mere.run guide music generate
          mere.run guide image generate --model image-zimage-turbo-4bit
          mere.run guide music generate --json
        """
    )

    @Flag(name: [.long], help: "List available guide topics.")
    var list: Bool = false

    @Flag(name: [.long], help: "List offline model handbook families and their managed model IDs.")
    var listModels: Bool = false

    @Option(name: [.long], help: "Focus the guide on a supported managed model ID.")
    var model: String?

    @Flag(name: [.long], help: "Emit JSON instead of Markdown.")
    var json: Bool = false

    @Flag(name: [.long], help: "Render the topic list as a Markdown table (redirect to a Markdown file).")
    var markdown: Bool = false

    @Argument(help: "Command path to read, for example: music generate.")
    var commandPath: [String] = []

    func run() throws {
        if listModels {
            print(try ModelGuideRegistry.renderList(json: json, markdown: markdown))
            return
        }
        if !list, commandPath.isEmpty, let model {
            let guide = try ModelGuideRegistry.guide(for: model)
            print(try Self.render(entry: guide.entry, model: model, json: json))
            return
        }
        if list || commandPath.isEmpty {
            if markdown {
                print(try Self.renderListMarkdown())
            } else {
                print(try Self.renderList(json: json))
            }
            return
        }

        let entry = try Self.resolveEntry(commandPath: commandPath, model: model)
        print(try Self.render(entry: entry, model: model, json: json))
    }

    static func resolveEntry(commandPath: [String], model: String?) throws -> GuideTopic {
        guard let entry = GuideRegistry.topic(matching: commandPath) else {
            let requested = GuideRegistry.normalizedCommandPath(commandPath).joined(separator: " ")
            throw ValidationError(
                """
                Unknown guide topic: \(requested)
                Run `mere.run guide --list` to see available topics.
                """
            )
        }

        try GuideRegistry.validate(model: model, for: entry)
        return entry
    }

    static func render(entry: GuideTopic, model: String?, json: Bool) throws -> String {
        let rawContent = try GuideRegistry.content(for: entry, model: model)
        let content: String
        if let model, !model.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            content = "> Model focus: `\(model)`\n\n" + rawContent
        } else {
            content = rawContent
        }

        if json {
            let payload = GuidePayload(
                topic: entry.topic,
                title: entry.title,
                commands: entry.commands,
                models: entry.models,
                content: content
            )
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            let data = try encoder.encode(payload)
            guard let rendered = String(data: data, encoding: .utf8) else {
                throw ValidationError("Failed to encode guide JSON as UTF-8.")
            }
            return rendered
        }

        return content
    }

    static func renderList(json: Bool) throws -> String {
        let topics = GuideRegistry.all
        if json {
            let payload = topics.map {
                GuideListItem(
                    topic: $0.topic,
                    title: $0.title,
                    commands: $0.commands,
                    models: $0.models
                )
            }
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            let data = try encoder.encode(payload)
            guard let rendered = String(data: data, encoding: .utf8) else {
                throw ValidationError("Failed to encode guide list JSON as UTF-8.")
            }
            return rendered
        }

        let rows = topics.map { topic in
            GuideListRow(
                topic: topic.topic,
                command: topic.commands.first ?? "",
                models: topic.models.isEmpty ? "-" : topic.models.joined(separator: ", "),
                title: topic.title
            )
        }
        let widths = GuideListWidths(rows: rows)
        var lines = [
            GuideListRow(
                topic: "Topic",
                command: "Command",
                models: "Models",
                title: "Title"
            ).render(widths: widths),
            String(repeating: "-", count: widths.total)
        ]
        lines.append(contentsOf: rows.map { $0.render(widths: widths) })
        lines.append("")
        lines.append("Read one with: mere.run guide <command path>")
        return lines.joined(separator: "\n")
    }

    static func renderListMarkdown() throws -> String {
        let topics = GuideRegistry.all
        var lines = [
            "| Topic | Command | Models | Title | Description |",
            "| --- | --- | --- | --- | --- |",
        ]
        for topic in topics {
            let command = topic.commands.first ?? ""
            // Use <br> so long model lists wrap inside the table cell instead of widening it.
            let models = topic.models.isEmpty ? "-" : topic.models.joined(separator: "<br>")
            let description = GuideRegistry.purposeSummary(for: topic)
            lines.append(
                "| \(escapeCell(topic.topic)) | `\(escapeCell(command))` "
                    + "| \(escapeCell(models)) | \(escapeCell(topic.title)) | \(escapeCell(description)) |"
            )
        }
        return lines.joined(separator: "\n")
    }

    /// Escape characters that would break a Markdown table cell.
    private static func escapeCell(_ value: String) -> String {
        value
            .replacingOccurrences(of: "|", with: "\\|")
            .replacingOccurrences(of: "\n", with: " ")
    }
}

struct GuideTopic: Equatable {
    let topic: String
    let title: String
    let commandPaths: [[String]]
    let models: [String]
    let resourceName: String

    var commands: [String] {
        commandPaths.map { $0.joined(separator: " ") }
    }
}

enum GuideRegistry {
    static let all: [GuideTopic] = [
        GuideTopic(topic: "audio-edit", title: "AuK (Tencent Hunyuan)",
            commandPaths: [["audio", "edit"]], models: ["audio-auk-base", "audio-auk-flash"],
            resourceName: "handbook-auk.md"),
        GuideTopic(
            topic: "image-generate",
            title: "Image Generate",
            commandPaths: [["image", "generate"]],
            models: [
                "image-zimage-turbo-4bit",
                "image-zimage-turbo",
                "image-zimage-base",
                "image-flux2-klein-4b-4bit",
                "image-flux2-klein-4b-bf16",
                "image-flux2-klein-9b-bf16",
                "image-flux2-klein-base-4b",
                "image-flux2-klein-base-9b",
                "image-bonsai-binary",
                "image-bonsai-ternary",
                "image-flux3-klein",
                "image-nemotron-labs-30b-a3b",
                "image-nemotron-labs-30b-a3b-q6",
                "image-nemotron-labs-30b-a3b-q8",
                "image-minimax-h3",
                "image-flux1-dev",
                "image-flux2-dev",
                "image-hidream-o1",
                "image-hidream-o1-dev",
                "image-sensenova-u1-5-8b-mot",
                "image-krea2-turbo",
                "image-krea2-raw",
                "image-qwen-21",
                "image-qwen-21-turbo",
                "image-qwen-edit-2511",
                "image-qwen-edit-2511-lightning",
                "image-ideogram4-sdnq-uint4",
                "image-ideogram4-6-dev",
                "image-ideogram4-6-dev-mlx-8bit",
                "image-cosmos3-super-t2i-4step",
            ],
            resourceName: "image-generate.md"
        ),
        GuideTopic(
            topic: "image-upscale",
            title: "Kandinsky ImageSR 2.0 (Kandinsky Lab)",
            commandPaths: [["image", "upscale"]],
            models: ["image-kandinsky-imagesr-2"],
            resourceName: "handbook-kandinsky-imagesr.md"
        ),
        GuideTopic(
            topic: "image-train-lora",
            title: "Image Train LoRA",
            commandPaths: [["image", "train-lora"]],
            models: [
                "image-krea2-raw",
                "image-krea2-turbo",
            ],
            resourceName: "image-train-lora.md"
        ),
        GuideTopic(
            topic: "image-validate",
            title: "Image Validate",
            commandPaths: [["image", "validate"]],
            models: [
                "image-zimage-turbo-4bit",
                "image-zimage-turbo",
                "image-flux2-klein-4b-bf16",
            ],
            resourceName: "image-validate.md"
        ),
        GuideTopic(
            topic: "text-chat",
            title: "Text Chat",
            commandPaths: [["text", "chat"]],
            models: [
                "text-chat-gemma4",
                "text-chat-gemma4-12b",
                "text-chat-gemma4-e4b-bf16",
                "text-chat-gemma4-31b-bf16",
                "text-chat-qwen36-35b-a3b-optiq-4bit",
                "text-chat-lfm25-2.6b-4bit",
                "text-chat-lfm25-a1b-8bit",
                LFM3Resources.text.id,
                LFM3Resources.vision.id,
                "text-chat-glm-4.7-flash",
            ],
            resourceName: "text-chat.md"
        ),
        GuideTopic(
            topic: "text-code",
            title: "Text Code",
            commandPaths: [["text", "code"]],
            models: [
                "text-code-qwen3-coder-next-q4-k-m",
                "text-code-north-mini",
                "text-agent-ornith-35b",
            ],
            resourceName: "text-code.md"
        ),
        GuideTopic(
            topic: "text-embed",
            title: "Text Embed",
            commandPaths: [["text", "embed"]],
            models: ["text-embed-qwen3-0.6b", EmbeddingGemma2Catalog.modelID, EmbeddingGemma2CoreMLCatalog.modelID] + PPLXEmbedV2Catalog.modelIDs,
            resourceName: "text-embed.md"
        ),
        GuideTopic(
            topic: "text-decide", title: "Text Decide", commandPaths: [["text", "decide"]],
            models: LayaCatalog.modelIDs + ClefCatalog.modelIDs + D1Catalog.modelIDs + [NemotronDecisionCatalog.modelID],
            resourceName: "text-decide.md"
        ),
        GuideTopic(
            topic: "text-classify", title: "Text Classify", commandPaths: [["text", "classify"]],
            models: [GLiNERCatalog.modelID], resourceName: "text-classify.md"
        ),
        GuideTopic(
            topic: "text-extract", title: "Text Extract", commandPaths: [["text", "extract"]],
            models: [GLiNERCatalog.modelID], resourceName: "text-extract.md"
        ),
        GuideTopic(
            topic: "text-anonymize",
            title: "Text Anonymize",
            commandPaths: [["text", "anonymize"]],
            models: ["text-anonymize-privacy-filter"],
            resourceName: "text-anonymize.md"
        ),
        GuideTopic(
            topic: "speech-synthesize",
            title: "Speech Synthesize",
            commandPaths: [["speech", "synthesize"]],
            models: [
                "speech-tts-qwen3-1.7b-voicedesign",
                "speech-tts-qwen3-1.7b-customvoice",
            ],
            resourceName: "speech-synthesize.md"
        ),
        GuideTopic(
            topic: "speech-transcribe",
            title: "Speech Transcribe",
            commandPaths: [["speech", "transcribe"]],
            models: [
                "speech-asr-parakeet-tdt-0.6b-v3",
                "speech-asr-qwen3-1.7b-8bit",
            ],
            resourceName: "speech-transcribe.md"
        ),
        GuideTopic(
            topic: "speech-profile",
            title: "Speech Profile",
            commandPaths: [
                ["speech", "profile"],
                ["speech", "profile", "list"],
                ["speech", "profile", "create"],
                ["speech", "profile", "delete"],
            ],
            models: [
                "speech-tts-qwen3-1.7b-customvoice",
                "speech-asr-parakeet-tdt-0.6b-v3",
                "speech-asr-qwen3-1.7b-8bit",
            ],
            resourceName: "speech-profile.md"
        ),
        GuideTopic(
            topic: "vision-caption",
            title: "Vision Caption",
            commandPaths: [["vision", "caption"]],
            models: [],
            resourceName: "vision-caption.md"
        ),
        GuideTopic(
            topic: "vision-embed",
            title: "Vision Embed",
            commandPaths: [["vision", "embed"]],
            models: [Qwen3VLEmbeddingCatalog.modelID],
            resourceName: "vision-embed.md"
        ),
        GuideTopic(
            topic: "vision-inspect",
            title: "Vision Inspect",
            commandPaths: [["vision", "inspect"]],
            models: [],
            resourceName: "vision-inspect.md"
        ),
        GuideTopic(
            topic: "vision-ground",
            title: "Vision Ground",
            commandPaths: [["vision", "ground"]],
            models: ["vision-ground-falcon-perception"],
            resourceName: "vision-ground.md"
        ),
        GuideTopic(
            topic: "vision-segment",
            title: "Vision Segment",
            commandPaths: [["vision", "segment"]],
            models: ["vision-segment-sam31"],
            resourceName: "vision-segment.md"
        ),
        GuideTopic(
            topic: "vision-track",
            title: "Vision Track",
            commandPaths: [["vision", "track"]],
            models: ["vision-segment-sam31"],
            resourceName: "vision-track.md"
        ),
        GuideTopic(
            topic: "vision-track-live",
            title: "Vision Track Live",
            commandPaths: [["vision", "track-live"]],
            models: ["vision-segment-sam31"],
            resourceName: "vision-track-live.md"
        ),
        GuideTopic(
            topic: "vision-pose",
            title: "Vision Pose",
            commandPaths: [["vision", "pose"]],
            models: [],
            resourceName: "vision-pose.md"
        ),
        GuideTopic(
            topic: "vision-flow",
            title: "Vision Flow",
            commandPaths: [["vision", "flow"]],
            models: [],
            resourceName: "vision-flow.md"
        ),
        GuideTopic(
            topic: "vision-geometry",
            title: "Vision Geometry",
            commandPaths: [["vision", "geometry"]],
            models: ["vision-geometry-moge2-small"],
            resourceName: "vision-geometry.md"
        ),
        GuideTopic(
            topic: "vision-geometry-multiview",
            title: "Vision Geometry Multiview",
            commandPaths: [["vision", "geometry-multiview"]],
            models: ["vision-geometry-da3-small"],
            resourceName: "vision-geometry-multiview.md"
        ),
        GuideTopic(
            topic: "vision-image-to-3d",
            title: "Native Image to 3D",
            commandPaths: [
                ["vision", "image-to-3d"],
                ["image", "reconstruct-3d"],
            ],
            models: ["image-3d-triposr"],
            resourceName: "vision-image-to-3d.md"
        ),
        GuideTopic(
            topic: "vision-image-to-3d-trellis2",
            title: "Native TRELLIS.2 Image to 3D",
            commandPaths: [
                ["vision", "image-to-3d-trellis2"],
                ["image", "reconstruct-3d-trellis2"],
            ],
            models: ["image-3d-trellis2-4b"],
            resourceName: "vision-image-to-3d-trellis2.md"
        ),
        GuideTopic(
            topic: "vision-image-to-3d-flito",
            title: "Native FLiTo Image to 3D",
            commandPaths: [["vision", "image-to-3d-flito"]],
            models: FLiToVariant.allCases.map(\.modelID),
            resourceName: "vision-image-to-3d-flito.md"
        ),
        GuideTopic(
            topic: "vision-image-to-3d-multiview",
            title: "Native Multi-view Image to 3D",
            commandPaths: [
                ["vision", "image-to-3d-multiview"],
                ["image", "reconstruct-3d-multiview"],
            ],
            models: ["image-3d-instantmesh-base"],
            resourceName: "vision-image-to-3d-multiview.md"
        ),
        GuideTopic(
            topic: "vision-depth-video",
            title: "Vision Depth Video",
            commandPaths: [["vision", "depth-video"]],
            models: [
                "vision-depth-vda-small",
                "vision-depth-vda-small-metric",
            ],
            resourceName: "vision-depth-video.md"
        ),
        GuideTopic(
            topic: "vision-ocr",
            title: "Vision OCR",
            commandPaths: [["vision", "ocr"]],
            models: ["vision-ocr-lighton-3-1b"],
            resourceName: "vision-ocr.md"
        ),
        GuideTopic(
            topic: "audio-enhance",
            title: "Audio Enhance",
            commandPaths: [["audio", "enhance"]],
            models: [
                "audio-enhance-ap-bwe-16kto48k",
                "audio-enhance-universr-audio",
            ],
            resourceName: "audio-enhance.md"
        ),
        GuideTopic(
            topic: "music-generate",
            title: "Music Generate",
            commandPaths: [["music", "generate"]],
            models: [
                "music-acestep-1.5-turbo",
                "music-acestep-xl-base",
                "music-acestep-xl-sft",
                "music-acestep-xl-turbo",
                "music-acestep-xl-turbo-lm4b",
                "music-minimax-music3",
                "music-yue2",
                "music-magenta-rt2-small",
                "music-magenta-rt2-base",
            ],
            resourceName: "music-generate.md"
        ),
        GuideTopic(
            topic: "music-analyze",
            title: "Music Analyze",
            commandPaths: [["music", "analyze"]],
            models: [
                "music-acestep-1.5-turbo",
                "music-acestep-xl-turbo-lm4b",
            ],
            resourceName: "music-analyze.md"
        ),
        GuideTopic(
            topic: "music-transcribe",
            title: "Music Transcribe",
            commandPaths: [["music", "transcribe"]],
            models: [
                "music-muscriptor-small",
                "music-muscriptor-medium",
                "music-muscriptor-large",
            ],
            resourceName: "music-transcribe.md"
        ),
        GuideTopic(
            topic: "music-separate",
            title: "Music Separate",
            commandPaths: [["music", "separate"]],
            models: [
                "music-separate-bs-roformer-viperx-1297",
                "music-separate-bs-roformer-4stem",
                "music-separate-mel-roformer-dereverb",
                "music-separate-mel-roformer-denoise",
                "music-separate-deformer-s",
                "music-separate-deformer-m",
                "music-separate-deformer-paper",
                "music-separate-deformer-paper-adv",
            ],
            resourceName: "music-separate.md"
        ),
        GuideTopic(
            topic: "sfx-generate",
            title: "SFX Generate",
            commandPaths: [["sfx", "generate"]],
            models: [
                "sfx-woosh-dflow",
                "sfx-woosh-flow",
            ],
            resourceName: "sfx-generate.md"
        ),
        GuideTopic(
            topic: "video-generate",
            title: "Video Generate",
            commandPaths: [["video", "generate"]],
            models: [
                "video-ltx2-distilled-bf16",
                "video-ltx23-av-mlx",
                "video-ltx23-full-mlx",
                "video-ltx23-a2vid-mlx",
            ],
            resourceName: "video-generate.md"
        ),
        GuideTopic(
            topic: "video-cosmos3",
            title: "Cosmos3-Edge",
            commandPaths: [["video", "cosmos3"], ["world", "serve"]],
            models: ["video-cosmos3-edge-mlx"],
            resourceName: "video-cosmos3.md"
        ),
        GuideTopic(
            topic: "video-export-latents",
            title: "Video Export Latents",
            commandPaths: [["video", "export-latents"]],
            models: ["video-ltx2-distilled-bf16"],
            resourceName: "video-export-latents.md"
        ),
        GuideTopic(
            topic: "api-serve",
            title: "API Serve",
            commandPaths: [["api", "serve"]],
            models: [
                "text-code-qwen3-coder-next-q4-k-m",
                "text-code-north-mini",
                "text-agent-ornith-35b",
                "text-chat-gemma4",
                "text-chat-gemma4-12b",
                "vision-chat-gemma4-12b",
                "text-chat-gemma4-e4b-bf16",
                "text-chat-gemma4-31b-bf16",
                "text-chat-qwen36-35b-a3b-optiq-4bit",
                "text-chat-lfm25-2.6b-4bit",
                "text-chat-lfm25-a1b-8bit",
                LFM3Resources.text.id,
                LFM3Resources.vision.id,
                "text-chat-mebot",
                "text-embed-qwen3-0.6b",
            ],
            resourceName: "api-serve.md"
        ),
        GuideTopic(
            topic: "open-webui",
            title: "Open WebUI",
            commandPaths: [["open-webui"]],
            models: [
                "text-chat-gemma4",
                "text-chat-gemma4-12b",
                "vision-chat-gemma4-12b",
                "text-chat-qwen36-35b-a3b-optiq-4bit",
                "text-embed-qwen3-0.6b",
            ],
            resourceName: "open-webui.md"
        ),
        GuideTopic(
            topic: "plugin",
            title: "Plugin",
            commandPaths: [
                ["plugin"],
                ["plugin", "list"],
                ["plugin", "info"],
                ["plugin", "install"],
                ["plugin", "doctor"],
            ],
            models: [],
            resourceName: "plugin.md"
        ),
        GuideTopic(
            topic: "status",
            title: "Status",
            commandPaths: [["status"]],
            models: [],
            resourceName: "status.md"
        ),
        GuideTopic(
            topic: "model-list",
            title: "Model List",
            commandPaths: [["model", "list"]],
            models: [],
            resourceName: "model-list.md"
        ),
        GuideTopic(
            topic: "model-runtime",
            title: "Model Runtime",
            commandPaths: [["model", "runtime"], ["model", "runtime", "get"], ["model", "runtime", "set"]],
            models: [
                "text-code-qwen3-coder-next-q4-k-m",
                "text-agent-qwen35-9b",
                "text-chat-gemma4",
                "text-chat-gemma4-12b",
                "vision-chat-gemma4-12b",
                "text-chat-qwen36-35b-a3b-optiq-4bit",
                "text-chat-lfm25-2.6b-4bit",
                "text-chat-lfm25-a1b-8bit",
                LFM3Resources.text.id,
                LFM3Resources.vision.id,
                "text-agent-deepseek-v4-flash",
                "text-chat-mebot",
            ],
            resourceName: "model-runtime.md"
        ),
        GuideTopic(
            topic: "model-benchmark",
            title: "Model Benchmark",
            commandPaths: [
                ["model", "benchmark"],
                ["model", "benchmark", "gemma4-kv"],
                ["model", "benchmark", "gemma4-mtp"],
                ["model", "benchmark", "q36-mtp"],
                ["model", "benchmark", "api-workload"],
                ["model", "benchmark", "chat"],
                ["model", "benchmark", "tool-calls"],
                ["model", "benchmark", "vlm"],
            ],
            models: [
                "text-chat-gemma4-26b-a4b-nvfp4",
                "text-chat-gemma4-12b-4bit",
                "text-chat-qwen36-35b-a3b-optiq-4bit",
                LFM3Resources.text.id,
                LFM3Resources.vision.id,
            ],
            resourceName: "model-benchmark.md"
        ),
        GuideTopic(
            topic: "model-capabilities",
            title: "Model Capabilities",
            commandPaths: [["model", "capabilities"]],
            models: [],
            resourceName: "model-capabilities.md"
        ),
        GuideTopic(
            topic: "model-info",
            title: "Model Info",
            commandPaths: [["model", "info"]],
            models: [],
            resourceName: "model-info.md"
        ),
        GuideTopic(
            topic: "model-pull",
            title: "Model Pull",
            commandPaths: [["model", "pull"]],
            models: [],
            resourceName: "model-pull.md"
        ),
        GuideTopic(
            topic: "model-remove",
            title: "Model Remove",
            commandPaths: [["model", "remove"]],
            models: [],
            resourceName: "model-remove.md"
        ),
        GuideTopic(
            topic: "model-storage",
            title: "Model Storage",
            commandPaths: [["model", "storage"], ["model", "gc"]],
            models: [],
            resourceName: "model-storage.md"
        ),
        GuideTopic(
            topic: "model-repair-manifests",
            title: "Model Repair Manifests",
            commandPaths: [["model", "repair-manifests"]],
            models: [],
            resourceName: "model-repair-manifests.md"
        ),
        GuideTopic(
            topic: "setup",
            title: "Setup",
            commandPaths: [["setup"]],
            models: [
                "text-code-qwen3-coder-next-q4-k-m",
                "text-agent-qwen35-9b",
                "text-code-north-mini",
                "text-agent-ornith-35b",
            ],
            resourceName: "setup.md"
        ),
        GuideTopic(
            topic: "agent-onboard",
            title: "Agent Onboard",
            commandPaths: [["agent", "onboard"]],
            models: [
                "text-code-qwen3-coder-next-q4-k-m",
                "text-agent-qwen35-9b",
                "text-code-north-mini",
                "text-agent-ornith-35b",
            ],
            resourceName: "agent-onboard.md"
        ),
        GuideTopic(
            topic: "agent-status",
            title: "Agent Status",
            commandPaths: [["agent", "status"]],
            models: [],
            resourceName: "agent-status.md"
        ),
        GuideTopic(
            topic: "agent-install-pi",
            title: "Agent Install Pi",
            commandPaths: [["agent", "install-pi"]],
            models: [],
            resourceName: "agent-install-pi.md"
        ),
        GuideTopic(
            topic: "agent-start",
            title: "Agent Start",
            commandPaths: [["agent", "start"]],
            models: [
                "text-code-qwen3-coder-next-q4-k-m",
                "text-agent-qwen35-9b",
                "text-code-north-mini",
                "text-agent-ornith-35b",
            ],
            resourceName: "agent-start.md"
        ),
    ]

    static func topic(matching commandPath: [String]) -> GuideTopic? {
        let normalized = normalizedCommandPath(commandPath)
        return all.first { topic in
            topic.commandPaths.contains(normalized)
        }
    }

    static func normalizedCommandPath(_ commandPath: [String]) -> [String] {
        commandPath.map {
            $0.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        }.filter { !$0.isEmpty }
    }

    static func validate(model: String?, for topic: GuideTopic) throws {
        guard let model else { return }
        let normalized = ManagedModelID.canonicalID(model.trimmingCharacters(in: .whitespacesAndNewlines).lowercased())
        guard !normalized.isEmpty else { return }
        guard topic.models.contains(normalized) else {
            let supported = topic.models.isEmpty ? "none" : topic.models.joined(separator: ", ")
            throw ValidationError(
                "Model \(model) is not covered by guide \(topic.topic). Supported model IDs: \(supported)."
            )
        }
    }

    static func content(for topic: GuideTopic, model: String? = nil) throws -> String {
        let normalizedModel = model?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        if topic.topic == "music-generate", normalizedModel == "music-yue2" {
            return try resourceContent(named: "handbook-yue2.md")
        }
        let resourceName = topic.topic == "music-generate"
            && normalizedModel == "music-minimax-music3"
            ? "music-generate-minimax-music3.md"
            : topic.resourceName
        return try resourceContent(named: resourceName)
    }

    static func resourceContent(named resourceName: String) throws -> String {
        let resource = resourceName as NSString
        let baseName = resource.deletingPathExtension
        let fileExtension = resource.pathExtension
        let nestedURL = Bundle.module.url(
            forResource: baseName,
            withExtension: fileExtension,
            subdirectory: "Guides"
        )
        let flatURL = Bundle.module.url(forResource: baseName, withExtension: fileExtension)
        guard let url = nestedURL ?? flatURL else {
            throw ValidationError("Guide resource missing: \(resourceName)")
        }
        return try String(contentsOf: url, encoding: .utf8)
    }

    /// First non-empty line of the guide's `## Purpose` section, used as a one-line description.
    static func purposeSummary(for topic: GuideTopic) -> String {
        guard let content = try? content(for: topic) else { return "" }
        var inPurpose = false
        for rawLine in content.components(separatedBy: "\n") {
            let line = rawLine.trimmingCharacters(in: .whitespaces)
            if line.lowercased().hasPrefix("## purpose") {
                inPurpose = true
                continue
            }
            guard inPurpose else { continue }
            if line.hasPrefix("#") { break } // reached the next section
            if line.isEmpty { continue }
            return line
        }
        return ""
    }
}

private struct GuidePayload: Encodable {
    let topic: String
    let title: String
    let commands: [String]
    let models: [String]
    let content: String
}

private struct GuideListItem: Encodable {
    let topic: String
    let title: String
    let commands: [String]
    let models: [String]
}

private struct GuideListRow {
    let topic: String
    let command: String
    let models: String
    let title: String

    func render(widths: GuideListWidths) -> String {
        [
            topic.padding(toLength: widths.topic, withPad: " ", startingAt: 0),
            command.padding(toLength: widths.command, withPad: " ", startingAt: 0),
            models.padding(toLength: widths.models, withPad: " ", startingAt: 0),
            title,
        ].joined(separator: "  ")
    }
}

private struct GuideListWidths {
    let topic: Int
    let command: Int
    let models: Int

    init(rows: [GuideListRow]) {
        topic = max("Topic".count, rows.map(\.topic.count).max() ?? 0)
        command = max("Command".count, rows.map(\.command.count).max() ?? 0)
        models = max("Models".count, rows.map(\.models.count).max() ?? 0)
    }

    var total: Int {
        topic + command + models + "Title".count + 6
    }
}
