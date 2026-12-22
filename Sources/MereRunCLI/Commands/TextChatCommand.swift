import ArgumentParser
import MereRunRelayKit
import Foundation
import MereRunContract
import MereRunCore
#if canImport(Darwin)
import Darwin
#elseif canImport(Glibc)
import Glibc
#endif

// MARK: - Text Chat Command

enum TextChatResponseFormat: String, CaseIterable, ExpressibleByArgument {
    case text
    case jsonObject = "json_object"
}

struct TextChat: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "chat",
        abstract: "Run local chat with text chat models.",
        discussion: """
        Auto-downloads models that allow it on first use. For text, the default is
        text-chat-gemma4-12b-4bit on Apple Silicon (MLX) and text-chat-qwen36-35b-a3b-ud-q4-k-m-gguf on
        Linux CUDA (llama.cpp). For --audio, Apple Silicon Macs with at least 64 GiB
        default to omni-chat-sov-omni-1-mini-mixed, which requires an explicit model pull.
        Known model IDs:
          - text-chat-gemma4-12b-4bit (Gemma 4 12B MLX 4-bit, default on Apple Silicon)
          - text-chat-qwen36-35b-a3b-optiq-4bit (Qwen3.6-35B-A3B OptiQ 4-bit)
          - text-chat-bonsai-27b-1bit (Bonsai 27B packed 1-bit Qwen3.6 vision/reasoning model)
          - text-chat-bonsai-2-{2b,4b,9b}-2bit (Bonsai 2 Small Hadamard 2-bit Qwen3.5 vision models)
          - text-chat-bonsai-2-27b-2bit (Bonsai 2 27B Hadamard 2-bit Qwen3.8 vision/reasoning model)
          - text-chat-bonsai-2-5-27b-2bit (Bonsai 2.5 27B Hadamard 2-bit vision and tool-calling model)
          - text-chat-bonsai-27b-2bit (Ternary Bonsai 27B packed 2-bit Qwen3.6 vision/reasoning model)
          - text-chat-qwen36-35b-a3b-ud-q4-k-m-gguf (Qwen3.6-35B-A3B GGUF, default on Linux CUDA)
          - text-agent-ornith-9b (Ornith 1.0 9B OptiQ, experimental coding-agent target)
          - text-agent-ornith-35b-mlx-4bit (Ornith 1.5 35B-A3B MLX speed tier)
          - text-agent-ornith-35b-mlx-6bit (Ornith 1.5 35B-A3B MLX balanced tier)
          - text-agent-ornith-35b-mlx-8bit (Ornith 1.5 35B-A3B MLX quantized quality tier)
          - text-agent-ornith-35b-mlx (Ornith 1.5 35B-A3B BF16 MLX coding-agent target)
          - text-chat-gemma4-12b (Gemma 4 12B dense native Swift runtime)
          - text-chat-gemma4-12b-4bit (Gemma 4 12B MLX 4-bit native Swift runtime)
          - text-chat-gemma4-26b-a4b-nvfp4 (Gemma 4 26B-A4B NVFP4 native Swift runtime)
          - text-chat-gemma4 (Gemma 4 31B; large/slow, kept for compatibility)
          - text-chat-gemma4-31b-bf16 (Gemma 4 31B native Swift runtime)
          - text-chat-gemma4-e4b-bf16 (Gemma 4 4B native Swift runtime)
          - text-chat-diffusiongemma-26b-optiq-4bit (DiffusionGemma 26B-A4B OptiQ native Swift runtime)
          - text-chat-laguna-s-2-1 (Poolside Laguna S 2.1 118B-A8B NVFP4 with DFlash)
          - text-chat-laguna-xs-2-1 (Poolside Laguna XS 2.1 33B-A3B NVFP4)
          - text-chat-nemotron-35-lightning (NVIDIA Nemotron 3.5 Lightning 30B-A3B NVFP4 with DSpark)
          - omni-chat-nemotron3-nano-30b-a3b-bf16 (NVIDIA Nemotron 3 Nano Omni BF16)
          - vision-chat-nemochonk-nano-95b-a7b (text and image chat, explicit model pull)
          - vision-chat-inkling-2-mini-base (raw text and image completion, explicit model pull)
          - text-chat-inkling-small (Inkling-Small 276B-A12B mixed MLX: routed-expert q2, non-routed BF16)
          - text-chat-lfm3-1.7b-qad-4bit (LiquidAI LFM3 text chat with DFlash2)
          - vision-chat-lfm3-2b-qad-4bit (LiquidAI LFM3-VL image and text chat with DFlash2)
          - text-chat-lfm25-1.2b-bf16 (LiquidAI LFM2.5 1.2B Instruct BF16 with DSpark)
          - text-chat-lfm25-1.2b-qad-4bit (LiquidAI LFM2.5 1.2B QAD 4-bit native MLX)
          - text-chat-lfm25-2.6b-bf16 (LiquidAI LFM2.5 2.6B BF16 with DSpark)
          - text-chat-lfm25-2.6b-qad-4bit (LiquidAI LFM2.5 2.6B QAD 4-bit native MLX)
          - text-chat-lfm25-24b-a2b-bf16 (LiquidAI LFM2.5 24B-A2B reasoning MoE, native BF16)
          - text-chat-lfm25-a1b-bf16 (LiquidAI LFM2.5 8B-A1B BF16 with DSpark)
          - text-chat-lfm25-2.6b-4bit (LiquidAI LFM2.5 2.6B dense MLX 4-bit native Swift runtime)
          - text-chat-lfm25-a1b-8bit (LiquidAI LFM2.5 8B-A1B MLX 8-bit native Swift runtime)
          - vision-chat-lfm25-3b-8bit (LiquidAI LFM2.5-VL 3B MLX 8-bit native vision-language runtime)
          - vision-chat-lfm25-3b-bf16 (LiquidAI LFM2.5-VL 3B BF16 native vision-language runtime with DSpark)
          - text-chat-glm-4.7-flash
        Models are cached under ~/Library/Application Support/MereRun/models/<model-id>.
        Thinking visibility follows the selected model; use --thinking to include it.
        Bonsai and R1-style lanes (text-agent-ornith-*) generate with thinking enabled even
        when it is hidden; pass --no-thinking to disable reasoning generation where supported.
        LFM2.5 24B-A2B always reasons; --no-thinking hides its reasoning output.
        Use --models-root or MERERUN_MODELS_DIR to override the model store path.
        """
    )

    @Option(name: [.customShort("p"), .long], help: "User prompt.")
    var prompt: String

    @Option(name: [.long], help: "Optional image path for vision-capable chat models such as Bonsai 27B or vision-chat-gemma4-12b.")
    var image: String?

    @Option(name: [.long], help: "Optional local audio path for audio-capable chat models.")
    var audio: String?

    @Option(name: [.long], help: "Optional local video path for video-capable chat models.")
    var video: String?

    @Option(name: [.customShort("s"), .customLong("system")], help: "System prompt.")
    var systemPrompt: String?

    @Option(name: [.long], help: "Max new tokens.")
    var maxTokens: Int = 2048

    @Option(
        name: [.customLong("context-size")],
        help: "Maximum prompt plus generation context. Bonsai supports 262144 tokens; Inkling-Small advertises 1048576 and defaults to 32768."
    )
    var contextSize: Int?

    @Option(name: [.long], help: "Temperature. Default: 0.7, or the model's published value where one exists (Laguna/Ornith: 1.0).")
    var temperature: Double?

    @Option(name: [.long], help: "Top-p. Default: 0.9, or the model's published value where one exists (Laguna: 1.0; Bonsai/Ornith: 0.95).")
    var topP: Double?

    @Option(name: [.customLong("top-k")], help: "Top-k sampling cutoff. Default: no cutoff, or the model's published value where one exists (Laguna/Bonsai/Ornith: 20).")
    var topK: Int?

    @Option(name: [.customLong("min-p")], help: "Min-p cutoff relative to the most likely token. Default: 0 (disabled), 0.005 for NemoChonk, or 0.02 for Laguna S 2.1.")
    var minP: Double?

    @Option(
        name: [.customLong("reasoning-effort")],
        help: "Reasoning effort from 0 through 1 for NemoChonk, Qwen3.8, Bonsai 2.5, and Muse Glimmer, or 0 through 0.99 for Inkling-Small."
    )
    var reasoningEffort: Double?

    @Option(name: [.long], help: "Quantize the KV cache to this many bits. Qwen-family, Inkling-Small, and LFM2.5 models support affine 4 or 8; Gemma4 also supports its model-specific schemes.")
    var kvBits: Double?

    @Option(name: [.long], help: "Gemma4 KV cache quantization backend: uniform, polar, or turboquant.")
    var kvQuantScheme: String?

    @Option(name: [.long], help: "Gemma4 KV cache quantization group size.")
    var kvGroupSize: Int?

    @Option(name: [.long], help: "Gemma4 token offset at which KV cache quantization begins.")
    var quantizedKVStart: Int?

    @Option(name: [.customShort("m"), .long], help: "Override model root directory (skips auto-download).")
    var modelRoot: String?

    /// Hardware-aware default chat model: the first candidate whose minimum unified
    /// memory fits the machine (via MereRunMachineProfile and the capability catalog).
    /// Apple Silicon picks Gemma 4 12B 4-bit. Linux first tries Qwen3.6-35B-A3B, as
    /// GGUF/llama.cpp on CUDA (~68 tok/s on GB10, vs ~13 for MLX there) or MLX
    /// otherwise, then Gemma 4 12B 4-bit. Nano is the final fallback everywhere. The
    /// capability contract's text chat default rules list the same candidates.
    static var defaultChatModelId: String {
        TextChatDefaultModel.current
    }

    static func defaultChatModelId(on machine: MereRunMachineProfile, linuxCUDA: Bool = false) -> String {
        TextChatDefaultModel.id(on: machine, linuxCUDA: linuxCUDA)
    }

    static func backendDescription(for modelID: String) -> String {
        if LFM3Resources.matching(modelID) != nil { return "LFM3 native MLX / Metal" }
        let normalizedModelID = modelID.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return NativeChatRuntime.commandFamily(modelID: normalizedModelID) == .gguf
            ? "llama.cpp/GGUF" : NativeMLXRuntime.backendDescription
    }

    static func ttftSeconds(for timing: ChatTiming) -> Double? {
        guard let firstTokenSeconds = timing.firstTokenSeconds else { return nil }
        return timing.loadSeconds
            + timing.prefillSeconds
            + (timing.cacheConversionSeconds ?? 0)
            + firstTokenSeconds
    }

    @Option(name: [.customLong("model")], help: "Canonical model id. If omitted, select a model for the input and hardware.")
    private var requestedModel: String?

    var model: String {
        requestedModel ?? TextChatDefaultModel.currentID(
            forAudio: audio.map { !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty } ?? false
        )
    }

    @Option(
        name: [.customLong("response-format")],
        help: "Response format: text or json_object. json_object uses constrained decoding on native MLX chat models."
    )
    var responseFormat: TextChatResponseFormat = .text

    @Option(name: [.customLong("lora")], help: "Optional cataloged adapter id or local LoRA .safetensors path for supported chat models.")
    var loraPath: String?

    @Option(name: [.customLong("lora-scale")], help: "LoRA adapter scale.")
    var loraScale: Double = 1.0

    @Flag(
        name: [.customLong("thinking"), .customLong("show-thinking")],
        inversion: .prefixedNo,
        help: "Show model reasoning output. Bonsai and R1-style lanes (text-agent-ornith-*) generate with thinking enabled by default; pass --no-thinking to disable reasoning generation where supported. LFM2.5 24B-A2B always reasons; --no-thinking hides its reasoning output."
    )
    var thinking: Bool?

    @Flag(name: [.customLong("stats")], help: "Print generation timing and tokens/sec.")
    var stats: Bool = false

    @Option(name: [.customLong("seed")], help: "Seed for Qwen-family sampling and DiffusionGemma canvas generation.")
    var seed: UInt64?

    @Flag(name: [.customLong("stream")], help: "Stream generated text to stdout as tokens arrive.")
    var stream: Bool = false

    @Option(
        name: [.customLong("markdown")],
        help: "Render streamed Markdown in terminals: auto, always, or never."
    )
    var markdown: TerminalMarkdownMode = .auto

    @Flag(
        name: [.customLong("show-unmasking")],
        help: "Show revision-aware DiffusionGemma canvas drafts on stderr."
    )
    var showUnmasking: Bool = false

    @Option(name: [.customLong("tools")], help: "Comma-separated built-in tool names: write_file, shell_exec.")
    var tools: String?

    @Flag(name: [.customLong("tool-loop")], help: "Enable agentic tool loop: generate → execute tool calls → feed results back → continue.")
    var toolLoop: Bool = false

    @Option(name: [.customLong("sandbox-dir")], help: "Working directory for tool execution (default: temp dir).")
    var sandboxDir: String?

    @Flag(name: [.customLong("allow-shell-exec")], help: "Allow the model to execute shell commands when shell_exec is enabled.")
    var allowShellExec: Bool = false

    @Flag(name: [.customLong("allow-absolute-tool-paths")], help: "Allow write_file to target absolute paths outside the sandbox.")
    var allowAbsoluteToolPaths: Bool = false

    @Flag(name: [.customLong("auto-approve-tools")], help: "Execute tool calls without interactive confirmation.")
    var autoApproveTools: Bool = false

    @Flag(name: [.short, .long], help: "Suppress progress output.")
    var quiet: Bool = false

    @Flag(name: [.customLong("preflight")], help: "Inspect the chat request without loading or downloading a model.")
    var preflight: Bool = false

    @Flag(name: [.customLong("json")], help: "With --preflight, emit a structured JSON report.")
    var json: Bool = false

    @Flag(name: [.customLong("require-installed")], help: "Require an installed model and never download implicitly.")
    var requireInstalled: Bool = false

    func run() async throws {
        // The capability gate already refused options this model's family rejects.
        let normalizedModelId = normalizedModelIdentifier
        let family = NativeChatRuntime.commandFamily(modelID: normalizedModelId)
        let installedModelPath = resolvedInstalledModelPath(modelID: normalizedModelId)
        if preflight {
            try emitPreflight(modelID: normalizedModelId, installedModelPath: installedModelPath)
            return
        }
        if requireInstalled {
            guard installedModelPath != nil else {
                if let lfm3 = LFM3Resources.matching(normalizedModelId) {
                    throw ValidationError(lfm3.installationHint)
                }
                throw ValidationError(
                    "Model '\(normalizedModelId)' is not installed. Run "
                        + "'mere.run model pull \(normalizedModelId)' explicitly."
                )
            }
        }
        let runtimeModelRoot = requireInstalled ? installedModelPath : modelRoot
        try MLXBundleSupport.ensureAvailable(quiet: quiet)

        let imageReference: String?
        if let image, !image.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            let trimmedImage = image.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmedImage.lowercased().hasPrefix("data:image/") {
                imageReference = trimmedImage
            } else {
                let imageURL = URL(fileURLWithPath: trimmedImage).standardizedFileURL
                guard FileManager.default.fileExists(atPath: imageURL.path) else {
                    throw ValidationError("Image file not found: \(imageURL.path)")
                }
                imageReference = imageURL.path
            }
        } else {
            imageReference = nil
        }
        let audioReference = try Self.resolveLocalMediaReference(audio, label: "Audio")
        let videoReference = try Self.resolveLocalMediaReference(video, label: "Video")

        var messages: [ChatMessage] = []
        if let systemPrompt, !systemPrompt.isEmpty {
            messages.append(ChatMessage(role: .system, content: systemPrompt))
        }
        messages.append(ChatMessage(
            role: .user,
            content: prompt,
            imageUrl: imageReference,
            audioUrl: audioReference,
            videoUrl: videoReference
        ))

        let toolDefs: [ToolDefinition]? = try tools.flatMap { raw in
            let names = raw.split(separator: ",").map { String($0).trimmingCharacters(in: .whitespaces) }
            return try BuiltinTools.resolve(names: names)
        }
        if toolDefs?.contains(where: { $0.name == "shell_exec" }) == true, !allowShellExec {
            throw ValidationError("The 'shell_exec' tool requires --allow-shell-exec.")
        }

        let lora: LoRA?
        if let loraPath, !loraPath.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            let resolved = try ManagedAdapterArgumentResolver.resolve(
                loraPath,
                baseModelID: model
            )
            lora = resolved.map { .local(path: $0, scale: loraScale) }
        } else {
            lora = nil
        }

        let request = try resolvedChatRequest(
            modelID: normalizedModelId, messages: messages, tools: toolDefs, lora: lora
        )

        let markdownPresentation = TerminalMarkdownPresentation.resolve(
            mode: markdown,
            stdoutIsTTY: CLIStdout.isInteractive(),
            isTextResponse: responseFormat == .text,
            environment: ProcessInfo.processInfo.environment
        )
        let streamingOutput = StreamingChatOutput(
            enabled: stream,
            markdownPresentation: markdownPresentation
        )
        let progressHandler = TextChatProgressHandler.make(
            quiet: quiet,
            streamingOutput: streamingOutput
        )

        let startTime = Date()
        if !quiet {
            CLIStderr.write("[runtime] text backend: \(Self.backendDescription(for: normalizedModelId))\n")
        }
        var lastGemma4MTPStats: Gemma4MTPStats?
        var lastLagunaDFlashStats: LagunaDFlashStats?
        var lastMuseDFlashStats: MuseGlimmerDFlashStats?
        var lastNemotronDSparkStats: NemotronHDSparkStats?
        var lastLFM3DFlash2Stats: LFM3DFlash2Stats?
        var lastLFM2DSparkStats: LFM2DSparkStats?
        var lastInkling2DSparkStats: Inkling2DSparkStats?
        let runtime: NativeChatRuntime
        do {
            // Selection reports missing models as request issues; the command surfaces
            // them as argument validation failures, as it did before this path moved.
            runtime = try NativeChatRuntime.command(
                modelID: normalizedModelId,
                modelPath: family == .laguna ? (modelRoot ?? installedModelPath) : runtimeModelRoot,
                gemma4KVCacheQuantization: family.usesGemma4
                    ? resolveGemma4KVCacheQuantization(for: normalizedModelId)
                    : Gemma4KVCacheQuantization()
            )
        } catch let issue as ChatRequestIssue {
            throw ValidationError(issue.localizedDescription)
        }
        let chatOnce: (ChatRequest) async throws -> ChatResponse = { request in
            let response = try await runtime.chat(request, progressHandler: progressHandler)
            let diagnostics = await runtime.diagnostics()
            lastGemma4MTPStats = diagnostics.gemma4MTP
            lastLagunaDFlashStats = diagnostics.lagunaDFlash
            lastMuseDFlashStats = diagnostics.museDFlash
            lastNemotronDSparkStats = diagnostics.nemotronDSpark
            lastLFM3DFlash2Stats = diagnostics.lfm3DFlash2
            lastLFM2DSparkStats = diagnostics.lfm2DSpark
            lastInkling2DSparkStats = diagnostics.inkling2DSpark
            return response
        }

        try await ChatGenerationOperation.withCleanup {
            if toolLoop, let toolDefs, !toolDefs.isEmpty {
                let sandbox: URL
                if let sandboxDir {
                    sandbox = URL(fileURLWithPath: sandboxDir).standardizedFileURL
                } else {
                    sandbox = FileManager.default.temporaryDirectory
                        .appendingPathComponent("mererun-tools-\(ProcessInfo.processInfo.processIdentifier)")
                }
                try FileManager.default.createDirectory(at: sandbox, withIntermediateDirectories: true)
                if !quiet { CLIStderr.write("[tool-loop] Sandbox: \(sandbox.path)\n") }
                let toolPolicy = BuiltinTools.ToolExecutionPolicy(
                    sandboxDir: sandbox,
                    allowShellExec: allowShellExec,
                    allowAbsolutePaths: allowAbsoluteToolPaths
                )

                var loopMessages = messages
                let maxIterations = 10

                for iteration in 0..<maxIterations {
                    var req = request
                    req.messages = loopMessages

                    let result = try await chatOnce(req)

                    guard let calls = result.toolCalls, !calls.isEmpty else {
                        if stream && streamingOutput.hasWritten {
                            streamingOutput.finishLine()
                        } else {
                            print(cleanResponse(result.response, showThinking: request.showThinking))
                        }
                        return
                    }

                    // Show the model's response (may contain text before/after tool calls)
                    let textBeforeTools = result.response
                        .replacingOccurrences(
                            of: "<\\|tool_call>.*?<tool_call\\|>",
                            with: "",
                            options: String.CompareOptions.regularExpression
                        )
                        .trimmingCharacters(in: CharacterSet.whitespacesAndNewlines)
                    if !textBeforeTools.isEmpty {
                        CLIStderr.write(cleanResponse(textBeforeTools, showThinking: request.showThinking) + "\n")
                    }

                    loopMessages.append(ChatMessage(
                        role: .assistant,
                        content: result.response,
                        reasoningContent: result.reasoningContent,
                        toolCalls: family == .lfm3 || family == .lfm3VL ? calls.map {
                            ChatMessageToolCall(name: $0.name, arguments: $0.jsonArguments ?? $0.arguments.mapValues { .string($0) })
                        } : nil
                    ))

                    for call in calls {
                        if !quiet { CLIStderr.write("[tool] \(call.name)(\(call.arguments.map { "\($0.key)=\($0.value.prefix(80))" }.joined(separator: ", ")))\n") }
                        let approved = BuiltinTools.canAutoApprove(call, autoApproveTools: autoApproveTools)
                            || confirmToolCall(
                                call,
                                sandbox: sandbox,
                                autoApproveToolsRequested: autoApproveTools
                            )
                        let output: String
                        if approved {
                            do {
                                output = try BuiltinTools.execute(call, policy: toolPolicy)
                            } catch {
                                output = "Error: \(error.localizedDescription)"
                            }
                        } else {
                            output = "Denied: tool execution was not approved."
                        }
                        if !quiet { CLIStderr.write("[tool] → \(output.prefix(200))\n") }
                        loopMessages.append(ChatMessage(role: .tool, content: output, name: call.name))
                    }

                    if !quiet { CLIStderr.write("[tool-loop] Iteration \(iteration + 1)/\(maxIterations)\n") }
                }

                CLIStderr.write("[tool-loop] Hit iteration limit (\(maxIterations))\n")
            } else {
                let result = try await chatOnce(request)
                let wroteStreamedOutput = stream && streamingOutput.hasWritten
                if wroteStreamedOutput {
                    // Finalize terminal presentation before diagnostics so, for
                    // example, --stats cannot appear inside an open code fence.
                    streamingOutput.finishLine()
                }

                let elapsed = Date().timeIntervalSince(startTime)
                if stats {
                    let e2eTps = elapsed > 0 ? Double(result.tokensGenerated) / elapsed : 0
                    if let timing = result.timing {
                        let decodeTps = timing.decodeTokensPerSecond
                            ?? (timing.decodeSeconds > 0 ? Double(result.tokensGenerated) / timing.decodeSeconds : 0)
                        var line = String(
                            format: "time=%.2fs load=%.2fs prefill=%.2fs decode=%.2fs tokens=%d decode_tps=%.2f e2e_tps=%.2f",
                            elapsed,
                            timing.loadSeconds,
                            timing.prefillSeconds,
                            timing.decodeSeconds,
                            result.tokensGenerated,
                            decodeTps,
                            e2eTps
                        )
                        if let prefillTps = timing.prefillTokensPerSecond {
                            line += String(format: " prefill_tps=%.2f", prefillTps)
                        }
                        if let firstToken = timing.firstTokenSeconds,
                           let ttft = Self.ttftSeconds(for: timing) {
                            line += String(format: " ttft_s=%.3f first_token_s=%.3f", ttft, firstToken)
                        }
                        if let diffusion = result.diffusion {
                            line += String(
                                format: " seed=%llu canvas_tokens=%d denoise_steps=%d work_tokens=%d canvas_tps=%.2f work_tps=%.2f",
                                diffusion.seed,
                                diffusion.canvasTokens,
                                diffusion.denoisingSteps,
                                diffusion.workTokens,
                                diffusion.canvasTokensPerSecond,
                                diffusion.workTokensPerSecond
                            )
                            if let firstDraftSeconds = diffusion.firstDraftSeconds {
                                line += String(format: " first_draft_s=%.3f", firstDraftSeconds)
                            }
                        }
                        CLIStderr.write("\(line)\n")
                        if let mtp = lastGemma4MTPStats {
                            CLIStderr.write(Self.formatGemma4MTPStats(mtp) + "\n")
                        }
                        if let dflash = lastLagunaDFlashStats {
                            CLIStderr.write(Self.formatLagunaDFlashStats(dflash) + "\n")
                        }
                        if let dflash = lastMuseDFlashStats {
                            CLIStderr.write(Self.formatMuseDFlashStats(dflash) + "\n")
                        }
                        if let dspark = lastNemotronDSparkStats {
                            CLIStderr.write(Self.formatNemotronDSparkStats(dspark) + "\n")
                        }
                        if let dflash = lastLFM3DFlash2Stats {
                            CLIStderr.write(Self.formatLFM3DFlash2Stats(dflash) + "\n")
                        }
                        if let dspark = lastLFM2DSparkStats {
                            CLIStderr.write(Self.formatLFM2DSparkStats(dspark) + "\n")
                        }
                    } else {
                        let line = String(format: "time=%.2fs tokens=%d tps=%.2f", elapsed, result.tokensGenerated, e2eTps)
                        CLIStderr.write("\(line)\n")
                        if let mtp = lastGemma4MTPStats {
                            CLIStderr.write(Self.formatGemma4MTPStats(mtp) + "\n")
                        }
                        if let dflash = lastLagunaDFlashStats {
                            CLIStderr.write(Self.formatLagunaDFlashStats(dflash) + "\n")
                        }
                        if let dflash = lastMuseDFlashStats {
                            CLIStderr.write(Self.formatMuseDFlashStats(dflash) + "\n")
                        }
                        if let dspark = lastNemotronDSparkStats {
                            CLIStderr.write(Self.formatNemotronDSparkStats(dspark) + "\n")
                        }
                        if let dflash = lastLFM3DFlash2Stats {
                            CLIStderr.write(Self.formatLFM3DFlash2Stats(dflash) + "\n")
                        }
                        if let dspark = lastLFM2DSparkStats {
                            CLIStderr.write(Self.formatLFM2DSparkStats(dspark) + "\n")
                        }
                    }
                }

                if stats, let dspark = lastInkling2DSparkStats {
                    let depths = dspark.depthCounts.sorted { $0.key < $1.key }.map { "\($0.key):\($0.value)" }.joined(separator: ",")
                    CLIStderr.write("inkling_dspark rounds=\(dspark.rounds) drafted=\(dspark.draftedTokens) accepted=\(dspark.acceptedTokens) depths=\(depths)\n")
                }

                if !wroteStreamedOutput {
                    print(family == .inkling2MiniBase ? result.response : cleanResponse(result.response, showThinking: request.showThinking))
                }
            }
        } cleanup: {
            await runtime.unload()
        }

    }

    func resolvedChatRequest(
        modelID: String, messages: [ChatMessage], tools: [ToolDefinition]? = nil, lora: LoRA? = nil
    ) throws -> ChatRequest {
        // `--max-tokens` defaults to 2048 independently of `--context-size`, and the
        // command previously left the generator to cap generation against the context.
        // Clamp instead of rejecting so lowering the context alone keeps working, and
        // leave a non-positive context to the resolver so it reports that field.
        let requestedMaxTokens =
            contextSize.map { $0 > 0 ? min(maxTokens, $0) : maxTokens } ?? maxTokens
        let request = ChatRequest(
            messages: messages, maxTokens: requestedMaxTokens, seed: seed,
            reasoningEffort: reasoningEffort,
            lora: lora, requiresJSON: responseFormat == .jsonObject, tools: tools,
            kvCacheMode: try resolveKVCacheMode(for: NativeChatRuntime.commandFamily(modelID: modelID)),
            maxContextTokens: contextSize, showUnmasking: showUnmasking
        )
        do {
            return try ChatRequestResolver.resolve(
                request, modelID: modelID,
                sampling: ChatSamplingOptions(
                    temperature: temperature, topP: topP, topK: topK, minP: minP, thinking: thinking
                ), policy: .command
            )
        } catch let issue as ChatRequestIssue {
            throw ValidationError(issue.localizedDescription)
        }
    }

    var normalizedModelIdentifier: String {
        let trimmed = model.trimmingCharacters(in: .whitespacesAndNewlines)
        let local = Inkling2Resources.localModelRoot(for: trimmed) != nil
            || NemoChonkResources.localModelRoot(for: trimmed) != nil
            || FlintResources.localModelRoot(for: trimmed) != nil
            || KolibriResources.localModelRoot(for: trimmed) != nil
            || SOVOmniResources.localModelRoot(for: trimmed) != nil
            || ModelFamilyIdentifier.lfm2Family(folder: trimmed) != nil
            || LFM3Resources.localModelRoot(for: trimmed) != nil
        return local ? trimmed : ManagedModelID.canonicalID(trimmed.lowercased())
    }

    private func resolvedInstalledModelPath(modelID: String) -> String? {
        if let modelRoot, !modelRoot.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            let url = URL(fileURLWithPath: modelRoot).standardizedFileURL
            return FileManager.default.fileExists(atPath: url.path) ? url.path : nil
        }
        if let managedID = SOVOmniResources.managedModelID(for: modelID) {
            return ManagedModelResolver.resolveInstalledModel(id: managedID)?.path
        }
        if let root = SOVOmniResources.localModelRoot(for: modelID) { return root.path }
        if let path = LFM3Resources.localModelRoot(for: modelID) { return path }
        if ModelFamilyIdentifier.lfm2Family(folder: modelID) != nil {
            return LFM2Resources.normalizedRootURL(
                URL(fileURLWithPath: (modelID as NSString).expandingTildeInPath)
            ).path
        }
        if let root = NemoChonkResources.localModelRoot(for: modelID) { return root }
        return Inkling2Resources.localModelRoot(for: modelID) ?? FlintResources.localModelRoot(for: modelID) ?? KolibriResources.localModelRoot(for: modelID) ?? ManagedModelResolver.resolveInstalledModel(id: modelID)?.path
    }

    private static func resolveLocalMediaReference(
        _ rawValue: String?,
        label: String
    ) throws -> String? {
        guard let rawValue else { return nil }
        let trimmed = rawValue.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }
        let url: URL
        if let parsed = URL(string: trimmed), parsed.scheme?.lowercased() == "file" {
            url = parsed
        } else {
            url = URL(fileURLWithPath: trimmed).standardizedFileURL
        }
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw ValidationError("\(label) file not found: \(url.path)")
        }
        return url.path
    }

    private func emitPreflight(modelID: String, installedModelPath: String?) throws {
        let report = makePreflightReport(
            modelID: modelID,
            installedModelPath: installedModelPath,
            resourceDiagnostics: MachineInferencePreflight.diagnostics(
                arguments: ["mere.run", "text", "chat", "--model", modelID]
            )
        )
        if json {
            print(try StructuredRunOutput.encode(GateWarned(report)))
        } else {
            print(report.summary)
            for diagnostic in report.diagnostics {
                print("[\(diagnostic.severity.rawValue)] \(diagnostic.title): \(diagnostic.message)")
            }
        }
    }

    func makePreflightReport(
        modelID: String,
        installedModelPath: String?,
        resourceDiagnostics: [PreflightDiagnostic] = []
    ) -> TextChatPreflightReport {
        var diagnostics = resourceDiagnostics
        let inkling2 = Inkling2Resources.localModelRoot(for: modelID) != nil
        let nemoChonk = NemoChonkResources.localModelRoot(for: modelID) != nil
        let flint = FlintResources.localModelRoot(for: modelID) != nil
        let kolibri = KolibriResources.handles(modelSpec: modelID)
        let localLFM2 = ModelFamilyIdentifier.lfm2Family(folder: modelID) != nil && installedModelPath != nil
        let lfm3 = LFM3Resources.matching(modelID)
        if let resources = lfm3 {
            if let installedModelPath {
                let issues = resources.validationMessages(in: URL(fileURLWithPath: installedModelPath))
                if !issues.isEmpty {
                    diagnostics.append(.init(
                        id: "text_chat_lfm3_incomplete", severity: .blocker,
                        title: "LFM3 checkpoint is incomplete or incompatible",
                        message: issues.joined(separator: " ")
                    ))
                }
            } else {
                diagnostics.append(.init(
                    id: "text_chat_model_not_installed", severity: .blocker,
                    title: "LFM3 model is not installed", message: resources.installationHint
                ))
            }
        } else if kolibri, installedModelPath == nil {
            diagnostics.append(.init(
                id: "text_chat_kolibri_root_required", severity: .blocker,
                title: "Kolibri checkpoint is required",
                message: "Pass a converted native Kolibri directory through --model or --model-root."
            ))
        } else if !inkling2, !nemoChonk, !kolibri, !flint, !localLFM2, modelID.isEmpty || ManagedModelCatalog.spec(for: modelID) == nil {
            diagnostics.append(.init(
                id: "text_chat_model_unknown",
                severity: .blocker,
                title: "Unknown chat model",
                message: "No managed model is cataloged as '\(modelID)'."
            ))
        }
        if requireInstalled, installedModelPath == nil, !kolibri, !flint, lfm3 == nil {
            diagnostics.append(.init(
                id: "text_chat_model_not_installed",
                severity: .blocker,
                title: "Chat model is not installed",
                message: "Install '\(modelID)' explicitly before running this workflow node."
            ))
        }
        if let image, !image.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
           !image.lowercased().hasPrefix("data:image/") {
            let imageURL = URL(fileURLWithPath: image).standardizedFileURL
            if !FileManager.default.fileExists(atPath: imageURL.path) {
                diagnostics.append(.init(
                    id: "text_chat_image_missing",
                    severity: .blocker,
                    title: "Chat image is missing",
                    message: "Image file not found: \(imageURL.path)"
                ))
            }
        }
        for (label, value) in [("Audio", audio), ("Video", video)] {
            guard let value, !value.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                continue
            }
            let url = URL(fileURLWithPath: value).standardizedFileURL
            if !FileManager.default.fileExists(atPath: url.path) {
                diagnostics.append(.init(
                    id: "text_chat_\(label.lowercased())_missing",
                    severity: .blocker,
                    title: "Chat \(label.lowercased()) is missing",
                    message: "\(label) file not found: \(url.path)"
                ))
            }
        }
        do {
            _ = try resolvedChatRequest(modelID: modelID, messages: [ChatMessage(role: .user, content: prompt)])
        } catch {
            diagnostics.append(.init(
                id: "text_chat_request_invalid", severity: .blocker,
                title: "Invalid chat request", message: error.localizedDescription
            ))
        }
        return TextChatPreflightReport(
            schemaVersion: 1,
            status: StructuredRunOutput.status(for: diagnostics),
            model: modelID,
            installed: installedModelPath != nil,
            modelPath: installedModelPath,
            diagnostics: diagnostics
        )
    }

    static func formatGemma4MTPStats(_ stats: Gemma4MTPStats) -> String {
        let state: String
        if stats.active {
            state = "active"
        } else if stats.available {
            state = stats.enabled ? "available" : "disabled"
        } else {
            state = stats.enabled ? "unavailable" : "disabled"
        }
        let reason = stats.reason.map { " reason=\($0)" } ?? ""
        return "mtp=\(state) block=\(stats.blockSize) threshold=\(stats.threshold) rounds=\(stats.rounds) drafted=\(stats.draftedTokens) accepted=\(stats.acceptedTokens) rejected=\(stats.rejectedTokens)\(reason)"
    }

    static func formatLagunaDFlashStats(_ stats: LagunaDFlashStats) -> String {
        String(
            format: "dflash=%@ proposals=%d routed=%d bypassed=%d drafted=%d accepted=%d acceptance=%.1f%% fallbacks=%d",
            stats.enabled ? "active" : "unavailable",
            stats.speculativeTokens,
            stats.routedRequests,
            stats.bypassedRequests,
            stats.draftedTokens,
            stats.acceptedDraftTokens,
            stats.acceptanceRate * 100,
            stats.adaptiveFallbacks
        )
    }

    static func formatMuseDFlashStats(_ stats: MuseGlimmerDFlashStats) -> String {
        let state: String
        if stats.active {
            state = "active"
        } else if stats.enabled {
            state = stats.assistantModelPath == nil ? "unavailable" : "fallback"
        } else {
            state = "disabled"
        }
        let reason = stats.reason.map { " reason=\($0)" } ?? ""
        return String(
            format: "muse_dflash=%@ proposals=%d rounds=%d drafted=%d accepted=%d acceptance=%.1f%% verify=%d recovery=%d fallback_forwards=%d adaptive_fallbacks=%d%@",
            state,
            stats.speculativeTokens,
            stats.rounds,
            stats.draftedTokens,
            stats.acceptedTokens,
            stats.acceptanceRate * 100,
            stats.targetVerificationForwards,
            stats.targetRecoveryForwards,
            stats.targetFallbackForwards,
            stats.adaptiveFallbacks,
            reason
        )
    }

    static func formatNemotronDSparkStats(_ stats: NemotronHDSparkStats) -> String {
        let state: String
        if stats.active {
            state = "active"
        } else if stats.enabled {
            state = stats.adaptiveFallbacks > 0 ? "fallback" : "available"
        } else {
            state = "unavailable"
        }
        let reason = stats.reason.map { " reason=\($0)" } ?? ""
        return String(
            format: "dspark=%@ block=%d rounds=%d drafted=%d accepted=%d acceptance=%.1f%% rejected=%d verification=%d recoveries=%d fallback_forwards=%d adaptive_fallbacks=%d%@",
            state,
            stats.speculativeTokens,
            stats.rounds,
            stats.draftedTokens,
            stats.acceptedDraftTokens,
            stats.acceptanceRate * 100,
            stats.rejectedDraftTokens,
            stats.targetVerificationForwards,
            stats.targetRecoveryForwards,
            stats.targetFallbackForwards,
            stats.adaptiveFallbacks,
            reason
        )
    }

    static func formatLFM3DFlash2Stats(_ stats: LFM3DFlash2Stats) -> String {
        let state = stats.nodes > 0 ? "tree" : "off"
        return "lfm3_dflash2=\(state) nodes=\(stats.nodes) vocab=\(stats.draftVocabulary) "
            + "rounds=\(stats.rounds) drafted=\(stats.drafted) accepted=\(stats.accepted) backend=\(stats.backend.rawValue)"
            + " ranking=\(stats.draftRanking?.rawValue ?? "off")"
    }

    static func formatLFM2DSparkStats(_ stats: LFM2DSparkStats) -> String {
        let state: String
        if stats.active {
            state = "active"
        } else if stats.enabled {
            state = stats.adaptiveFallbacks > 0 ? "fallback" : "available"
        } else {
            state = "unavailable"
        }
        let reason = stats.reason.map { " reason=\($0)" } ?? ""
        return String(
            format: "lfm25_dspark=%@ block=%d rounds=%d drafted=%d accepted=%d acceptance=%.1f%% rejected=%d verification=%d recoveries=%d fallback_forwards=%d adaptive_fallbacks=%d%@",
            state,
            stats.speculativeTokens,
            stats.rounds,
            stats.draftedTokens,
            stats.acceptedDraftTokens,
            stats.acceptanceRate * 100,
            stats.rejectedDraftTokens,
            stats.targetVerificationForwards,
            stats.targetRecoveryForwards,
            stats.targetFallbackForwards,
            stats.adaptiveFallbacks,
            reason
        )
    }

    func cleanResponse(_ response: String, showThinking: Bool) -> String {
        guard !showThinking else { return response }
        return ChatReasoningMarkup.splitThinkBlocks(in: response).visibleContent
    }

    func resolveGemma4KVCacheQuantization(for modelId: String) throws -> Gemma4KVCacheQuantization {
        let usesTurboDefaults = Gemma4Resources.usesTurboDefaults(modelSpec: modelId)
            && Gemma4Resources.supportsDefaultTurboKVQuantization
        let defaultScheme = usesTurboDefaults
            ? Gemma4Resources.defaultTurboKVQuantizationScheme.rawValue
            : Gemma4Resources.defaultKVQuantizationScheme.rawValue
        let scheme = try parseGemma4KVQuantizationScheme(kvQuantScheme ?? defaultScheme)

        return Gemma4KVCacheQuantization(
            bits: kvBits ?? (usesTurboDefaults ? Gemma4Resources.defaultTurboKVBits : nil),
            scheme: scheme,
            groupSize: kvGroupSize ?? Gemma4Resources.defaultKVGroupSize,
            quantizedStart: quantizedKVStart ?? (usesTurboDefaults
                ? Gemma4Resources.defaultTurboQuantizedKVStart
                : Gemma4Resources.defaultQuantizedKVStart)
        )
    }

    /// The affine KV cache mode for the Qwen-family, Inkling, and LFM2.5 runtimes. The capability
    /// gate refuses other widths and schemes on the Qwen family, and warns that they have no
    /// effect on Inkling and LFM2.5, which then keep a full-precision cache. A Qwen-family scheme
    /// without a width is the one cross-option mistake left to catch here.
    func resolveKVCacheMode(for family: MereRunCapabilityCatalog.TextChatFamily) throws -> RuntimeKVCacheMode? {
        switch family {
        case .q35, .q35VL, .q38, .qwen4, .bonsai25:
            guard let kvBits else {
                if kvQuantScheme != nil {
                    throw ValidationError("Qwen-family KV cache options require --kv-bits 4 or --kv-bits 8.")
                }
                return nil
            }
            return kvBits == 4 ? .affine4 : .affine8
        case .inkling, .lfm2, .lfm2A2B, .lfm2A1B, .lfm2VL:
            switch kvBits {
            case 4: return .affine4
            case 8: return .affine8
            default: return nil
            }
        default:
            return nil
        }
    }

    private func parseGemma4KVQuantizationScheme(_ raw: String) throws -> Gemma4KVQuantizationScheme {
        guard let scheme = Gemma4KVQuantizationScheme(
            rawValue: raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        ) else {
            throw ValidationError("Unsupported --kv-quant-scheme '\(raw)'. Expected 'uniform', 'polar', or 'turboquant'.")
        }
        return scheme
    }

    private func confirmToolCall(
        _ call: ToolCall,
        sandbox: URL,
        autoApproveToolsRequested: Bool = false
    ) -> Bool {
        guard Self.stdinIsInteractive() else {
            if autoApproveToolsRequested && call.name == "shell_exec" {
                CLIStderr.write("[tool] Denied shell_exec: this tool always requires interactive approval, even when --auto-approve-tools is set.\n")
            } else {
                CLIStderr.write("[tool] Denied \(call.name): stdin is not interactive. Re-run with --auto-approve-tools to allow non-interactive execution.\n")
            }
            return false
        }

        let args = call.arguments
            .sorted { $0.key < $1.key }
            .map { "\($0.key)=\($0.value)" }
            .joined(separator: ", ")
        CLIStderr.write("[tool] Approve \(call.name)(\(args)) in \(sandbox.path)? [y/N] ")

        guard let line = readLine(strippingNewline: true)?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased() else {
            return false
        }
        return line == "y" || line == "yes"
    }

    private static func stdinIsInteractive() -> Bool {
        CLIStdin.isInteractive()
    }
}

struct TextChatPreflightReport: Codable, Equatable {
    let schemaVersion: Int
    let status: StructuredRunStatus
    let model: String
    let installed: Bool
    let modelPath: String?
    let diagnostics: [PreflightDiagnostic]

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case status
        case model
        case installed
        case modelPath = "model_path"
        case diagnostics
    }

    var summary: String {
        "\(status.rawValue): \(model) \(installed ? "is installed" : "is not installed")"
    }
}

enum TextChatProgressHandler {
    static func make(
        quiet: Bool,
        streamingOutput: StreamingChatOutput,
        diagnosticWriter: @escaping @Sendable (String) -> Void = CLIStderr.write
    ) -> (@Sendable (ChatProgress) -> Void)? {
        guard !quiet || streamingOutput.enabled else {
            return nil
        }

        return { progress in
            if let diffusion = progress.diffusion {
                guard !quiet else { return }
                let terminator = diffusion.blockComplete ? "\n" : "\r"
                diagnosticWriter(
                    "[unmasking canvas=\(diffusion.canvasIndex) step=\(diffusion.step)/\(diffusion.totalSteps)] "
                        + diffusion.draftText
                        + "\u{001B}[K"
                        + terminator
                )
                return
            }
            if streamingOutput.write(progress: progress) {
                return
            }
            guard !quiet else {
                return
            }
            diagnosticWriter("[\(progress.stage.rawValue)] \(progress.message ?? "")\n")
        }
    }
}

final class StreamingChatOutput: @unchecked Sendable {
    let enabled: Bool

    private let lock = NSLock()
    private var wroteOutput = false
    private let writer: @Sendable (String) -> Void
    private let markdownStream: TerminalMarkdownStream?

    init(
        enabled: Bool,
        markdownPresentation: TerminalMarkdownPresentation = .raw,
        writer: @escaping @Sendable (String) -> Void = CLIStdout.write
    ) {
        self.enabled = enabled
        self.writer = writer
        self.markdownStream = markdownPresentation.rendersMarkdown
            ? TerminalMarkdownStream(presentation: markdownPresentation, writer: writer)
            : nil
    }

    var hasWritten: Bool {
        lock.lock()
        defer { lock.unlock() }
        return wroteOutput
    }

    func write(progress: ChatProgress) -> Bool {
        guard enabled, progress.stage == .generating else {
            return false
        }

        let text = progress.message ?? ""
        guard !text.isEmpty, text != "Generating..." else {
            return true
        }

        lock.lock()
        defer { lock.unlock() }
        if let markdownStream {
            markdownStream.append(text)
        } else {
            writer(text)
        }
        wroteOutput = true
        return true
    }

    func finishLine() {
        lock.lock()
        defer { lock.unlock() }
        if let markdownStream {
            markdownStream.finish()
        } else {
            writer("\n")
        }
    }
}
