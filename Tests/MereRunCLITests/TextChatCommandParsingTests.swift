import MereRunContract
import XCTest
@testable import MereRunCLI
@testable import MereRunCore

private typealias ChatFamily = MereRunCapabilityCatalog.TextChatFamily

/// The capability gate's decision for `text chat` with these arguments.
private func gate(_ arguments: String...) throws -> MereRunFamilyResolutionReport {
    try XCTUnwrap(CLICapabilityGate.evaluate(commandLine: ["text", "chat", "--prompt", "hi"] + arguments)).report
}

final class TextChatCommandParsingTests: XCTestCase {
    func testSOVOmniRoutesManagedIDAndUpstreamNameWithAudio() throws {
        for model in [SOVOmniResources.modelID, SOVOmniResources.repository,
                      SOVOmniResources.mixedModelID, SOVOmniResources.mixedRepository] {
            let report = try gate("--model", model, "--audio", "/tmp/spoken.wav", "--top-k", "64")
            XCTAssertEqual(report.family, ChatFamily.sovOmni.rawValue)
            XCTAssertEqual(report.violations, [])
            XCTAssertEqual(report.warnings, [])
            XCTAssertFalse(try gate("--model", model, "--image", "/tmp/visual.png").violations.isEmpty)
        }
    }

    func testAudioDefaultUsesSOVOmniAtItsRecommendedMemoryTier() {
        let recommendedMac = MereRunMachineProfile(
            physicalMemoryBytes: 64 * 1_073_741_824, processorName: "Apple Silicon", isAppleSiliconMac: true
        )
        let smallerMac = MereRunMachineProfile(
            physicalMemoryBytes: 48 * 1_073_741_824, processorName: "Apple Silicon", isAppleSiliconMac: true
        )
        let linux = MereRunMachineProfile(
            physicalMemoryBytes: 64 * 1_073_741_824, processorName: "Linux", isAppleSiliconMac: false, isLinux: true
        )
        XCTAssertEqual(TextChatDefaultModel.id(on: recommendedMac, forAudio: true), SOVOmniResources.mixedModelID)
        XCTAssertEqual(TextChatDefaultModel.id(on: recommendedMac), Gemma4Resources.twelveB4BitModelId)
        XCTAssertEqual(TextChatDefaultModel.id(on: smallerMac, forAudio: true), Gemma4Resources.twelveB4BitModelId)
        XCTAssertEqual(TextChatDefaultModel.id(on: linux, linuxCUDA: true, forAudio: true), "text-chat-qwen36-35b-a3b-ud-q4-k-m-gguf")
    }

    func testAudioDefaultAgreesWithCapabilityGateAndRespectsExplicitModel() throws {
        let audio = ["--audio", "/tmp/spoken.wav"]
        let command = try TextChat.parse(["--prompt", "hi"] + audio)
        let report = try gate("--audio", "/tmp/spoken.wav")
        XCTAssertEqual(report.family, NativeChatRuntime.commandFamily(modelID: command.model).rawValue)
        if command.model == SOVOmniResources.mixedModelID {
            XCTAssertEqual(report.violations, [])
            XCTAssertEqual(report.warnings, [])
        }
        let explicit = try TextChat.parse(["--prompt", "hi", "--model", SOVOmniResources.modelID] + audio)
        XCTAssertEqual(explicit.model, SOVOmniResources.modelID)
        let blank = try TextChat.parse(["--prompt", "hi", "--audio", " "])
        XCTAssertEqual(blank.model, TextChat.defaultChatModelId)
        XCTAssertEqual(try gate("--audio", " ").family, NativeChatRuntime.commandFamily(modelID: blank.model).rawValue)
    }

    func testTextChatDefaultsToNonStreamingCLIOutput() throws {
        let cmd = try TextChat.parse([
            "--prompt", "Say hello",
        ])

        XCTAssertFalse(cmd.stream)
        XCTAssertEqual(cmd.prompt, "Say hello")
        XCTAssertEqual(cmd.model, TextChat.defaultChatModelId)
        XCTAssertEqual(cmd.responseFormat, .text)
        XCTAssertEqual(cmd.markdown, .auto)
    }

    func testTextChatDefaultModelSelectionForMemoryBands() {
        let compactAppleSilicon = MereRunMachineProfile(
            physicalMemoryBytes: 24 * 1_073_741_824,
            processorName: "Apple Silicon",
            isAppleSiliconMac: true
        )
        let undersizedAppleSilicon = MereRunMachineProfile(
            physicalMemoryBytes: 8 * 1_073_741_824,
            processorName: "Apple Silicon",
            isAppleSiliconMac: true
        )

        XCTAssertEqual(
            TextChat.defaultChatModelId(on: compactAppleSilicon),
            Gemma4Resources.twelveB4BitModelId
        )
        XCTAssertEqual(
            TextChat.defaultChatModelId(on: undersizedAppleSilicon),
            Gemma4Resources.nanoModelId
        )
    }

    func testTextChatParsesStreamingFlag() throws {
        let cmd = try TextChat.parse([
            "--prompt", "Stream this",
            "--stream",
            "--markdown", "never",
        ])

        XCTAssertTrue(cmd.stream)
        XCTAssertEqual(cmd.markdown, .never)
    }

    func testTextChatParsesDiffusionGemmaModel() throws {
        let cmd = try TextChat.parse([
            "--model", DiffusionGemmaResources.modelID,
            "--max-tokens", "256",
            "--seed", "123",
            "--show-unmasking",
            "--prompt", "Explain block diffusion.",
        ])

        XCTAssertEqual(cmd.model, DiffusionGemmaResources.modelID)
        XCTAssertEqual(cmd.maxTokens, DiffusionGemmaResources.maximumCanvasLength)
        XCTAssertEqual(cmd.seed, 123)
        XCTAssertTrue(cmd.showUnmasking)
        let report = try gate("--model", DiffusionGemmaResources.modelID, "--seed", "123", "--show-unmasking")
        XCTAssertEqual(report.family, "diffusion-gemma")
        XCTAssertEqual(report.violations, [])
    }

    func testTextChatGateRejectsDiffusionOptionsForOtherModels() throws {
        let report = try gate("--model", Gemma4Resources.nanoModelId, "--seed", "123", "--show-unmasking")
        XCTAssertEqual(report.violations, [
            "--seed is not supported by Gemma 4. It applies to DiffusionGemma, Recursive Flint, NemoChonk Nano Preview, Inkling 2 Small, Inkling 2 Mini, Inkling 2 Mini Base, Kolibri 1, LFM3, LFM3-VL, Qwen3.6 text, Qwen3.6 vision, Qwen3.8, Qwen4 and Bonsai 2.5.",
            "--show-unmasking is not supported by Gemma 4. It applies to DiffusionGemma."
        ])
    }

    /// The Qwen-family runtimes honor a request seed for token sampling and MTP acceptance.
    func testTextChatGateAcceptsSeedForQwenFamilyModels() throws {
        for model in [Q35Resources.q36NanoModelId, Q35Resources.bonsai27B1BitModelId, Q35Resources.q38TwentySevenBModelId] {
            XCTAssertEqual(try gate("--model", model, "--seed", "7").violations, [], model)
        }
    }

    func testDiffusionDraftProgressUsesStderrWithoutMarkingFinalOutputStreamed() throws {
        let stdout = TextOutputRecorder()
        let stderr = TextOutputRecorder()
        let streamingOutput = StreamingChatOutput(enabled: true, writer: stdout.write)
        let progressHandler = try XCTUnwrap(TextChatProgressHandler.make(
            quiet: false,
            streamingOutput: streamingOutput,
            diagnosticWriter: stderr.write
        ))

        progressHandler(ChatProgress(
            stage: .generating,
            diffusion: ChatDiffusionProgress(
                draftText: "The [Mask] answer",
                step: 2,
                totalSteps: 48,
                canvasIndex: 1,
                blockComplete: true
            )
        ))

        XCTAssertEqual(stdout.value, "")
        XCTAssertFalse(streamingOutput.hasWritten)
        XCTAssertTrue(stderr.value.contains("canvas=1 step=2/48"))
        XCTAssertTrue(stderr.value.contains("The [Mask] answer"))
    }

    func testQuietStreamingKeepsGeneratingCallbackAndSuppressesDiagnostics() throws {
        let stdout = TextOutputRecorder()
        let stderr = TextOutputRecorder()
        let streamingOutput = StreamingChatOutput(enabled: true, writer: stdout.write)
        let progressHandler = try XCTUnwrap(
            TextChatProgressHandler.make(
                quiet: true,
                streamingOutput: streamingOutput,
                diagnosticWriter: stderr.write
            )
        )

        progressHandler(ChatProgress(stage: .loadingModel, message: "Loading model"))
        progressHandler(ChatProgress(stage: .generating, message: "live token"))

        XCTAssertEqual(stdout.value, "live token")
        XCTAssertEqual(stderr.value, "")
        XCTAssertTrue(streamingOutput.hasWritten)
    }

    func testQuietNonStreamingDisablesProgressCallback() {
        let streamingOutput = StreamingChatOutput(enabled: false)

        XCTAssertNil(
            TextChatProgressHandler.make(
                quiet: true,
                streamingOutput: streamingOutput
            )
        )
    }

    func testTextChatParsesJSONObjectResponseFormatForQ36() throws {
        let cmd = try TextChat.parse([
            "--model", Q35Resources.q36NanoModelId,
            "--response-format", "json_object",
            "--prompt", "Return an object",
        ])

        XCTAssertEqual(cmd.responseFormat, .jsonObject)
        XCTAssertEqual(try gate("--model", cmd.model, "--response-format", "json_object").violations, [])
    }

    func testTextChatRejectsJSONObjectResponseFormatForGGUF() throws {
        let cmd = try TextChat.parse([
            "--model", ModelResolver.ModelID.q36NanoGGUF.rawValue,
            "--response-format", "json_object",
            "--prompt", "Return an object",
        ])

        XCTAssertEqual(cmd.responseFormat, .jsonObject)
        XCTAssertEqual(
            try gate("--model", cmd.model, "--response-format", "json_object").violations,
            ["--response-format json_object is not supported by llama.cpp GGUF; it runs text. Remove --response-format or pass text."]
        )
    }

    func testTextChatParsesLoRAAdapterOptions() throws {
        let cmd = try TextChat.parse([
            "--prompt", "Use adapter",
            "--lora", "/tmp/adapter.safetensors",
            "--lora-scale", "0.75",
        ])

        XCTAssertEqual(cmd.loraPath, "/tmp/adapter.safetensors")
        XCTAssertEqual(cmd.loraScale, 0.75)
    }

    func testTextChatBackendDescriptionIdentifiesNativeMLXModels() {
        let backend = TextChat.backendDescription(for: Gemma4Resources.twelveB4BitModelId)

        XCTAssertTrue(backend.contains("native MLX"))
    }

    func testBonsai2SmallParsesAsNativeVisionWithBoundedContext() throws {
        for id in [Q35Resources.bonsai2TwoBModelId, Q35Resources.bonsai2FourBModelId,
                   Q35Resources.bonsai2NineBModelId] {
            let command = try TextChat.parse([
                "--model", id, "--prompt", "Describe this image", "--image", "photo.png",
                "--context-size", "8192", "--kv-bits", "4", "--seed", "7",
            ])
            XCTAssertEqual(command.model, id)
            XCTAssertEqual(command.contextSize, 8192)
            XCTAssertTrue(TextChat.backendDescription(for: id).contains("native MLX"))
            XCTAssertEqual(try command.resolveKVCacheMode(for: .q35VL), .affine4)
            let report = try gate("--model", id, "--image", "photo.png", "--seed", "7")
            XCTAssertEqual(report.family, "q35-vl")
            XCTAssertEqual(report.violations, [])
        }
    }

    func testLFM3RoutesTextAndVisionWithSeedAndThinkingOptions() throws {
        let text = LFM3Resources.text.id, vision = LFM3Resources.vision.id
        let report = try gate("--model", vision, "--image", "photo.png", "--seed", "42", "--no-thinking")
        XCTAssertEqual(report.family, "lfm3-vl")
        for id in [text, vision] {
            let preflight = try TextChat.parse(["--model", id, "--prompt", "hi", "--preflight"])
            let result = preflight.makePreflightReport(modelID: id, installedModelPath: nil)
            XCTAssertFalse(result.installed)
            XCTAssertEqual(result.diagnostics.map(\.id), ["text_chat_model_not_installed"])
            XCTAssertTrue(try XCTUnwrap(result.diagnostics.first).message.contains("--accept-model-license"))
        }
        XCTAssertTrue(report.violations.isEmpty)
        XCTAssertFalse(try gate("--model", text, "--image", "photo.png").violations.isEmpty)
        XCTAssertFalse(try gate("--model", text, "--kv-bits", "4").violations.isEmpty)
        XCTAssertFalse(try gate("--model", vision, "--response-format", "json_object").violations.isEmpty)
        XCTAssertFalse(try gate("--model", text, "--lora", "adapter").violations.isEmpty)
        let command = try TextChat.parse(["--model", text, "--prompt", "hello", "--no-thinking", "--seed", "42"])
        let request = try command.resolvedChatRequest(modelID: text, messages: [.init(role: .user, content: "hello")])
        XCTAssertEqual(request.temperature, 0.1)
        XCTAssertEqual(request.topP, 1)
        XCTAssertEqual(request.topK, 50)
        XCTAssertEqual(request.repetitionPenalty, 1.1)
        XCTAssertEqual(request.seed, 42)
        XCTAssertFalse(request.showThinking)
    }

    func testDenseLFM2ParsesAsNativeMLX() throws {
        let command = try TextChat.parse([
            "--model", LFM2Resources.denseModelId,
            "--prompt", "Explain local inference",
        ])

        XCTAssertEqual(command.model, LFM2Resources.denseModelId)
        XCTAssertTrue(TextChat.backendDescription(for: command.model).contains("native MLX"))
    }

    func testInklingParsesAsNativeMLXWithOperationalContext() throws {
        let command = try TextChat.parse([
            "--model", InklingResources.modelID,
            "--context-size", "32768",
            "--prompt", "Plan a migration",
        ])

        XCTAssertEqual(command.model, InklingResources.modelID)
        XCTAssertEqual(command.contextSize, InklingResources.defaultContextLength)
        XCTAssertTrue(TextChat.backendDescription(for: command.model).contains("native MLX"))
        XCTAssertEqual(
            try gate("--model", command.model, "--response-format", "json_object").violations,
            ["--response-format json_object is not supported by Inkling-Small; it runs text. Remove --response-format or pass text."]
        )
    }

    func testInklingParsesAndValidatesReasoningEffort() throws {
        let command = try TextChat.parse([
            "--model", InklingResources.modelID,
            "--reasoning-effort", "0.2",
            "--prompt", "Answer directly",
        ])

        XCTAssertEqual(command.reasoningEffort, 0.2)
        XCTAssertEqual(try gate("--model", command.model, "--reasoning-effort", "0.2").violations, [])
        XCTAssertEqual(
            try gate("--model", command.model, "--reasoning-effort", "1").violations,
            ["--reasoning-effort 1 is not supported by Inkling-Small; use a value from 0 to 0.99."]
        )
        XCTAssertEqual(
            try gate("--model", Gemma4Resources.twelveB4BitModelId, "--reasoning-effort", "0.2").violations,
            ["--reasoning-effort is not supported by Gemma 4. It applies to NemoChonk Nano Preview, Inkling 2 Small, Inkling 2 Mini, Inkling-Small, Muse Glimmer, Qwen3.8, Qwen4 and Bonsai 2.5."]
        )
    }

    func testGlimmer15PackedModelRoutesToNativeVisionChat() throws {
        let id = MuseGlimmerResources.glimmer15ModelId
        let command = try TextChat.parse(["--model", id, "--image", "a.png",
                                          "--reasoning-effort", "0.75", "--prompt", "Describe this."])
        XCTAssertEqual(command.model, id)
        XCTAssertTrue(TextChat.backendDescription(for: command.model).contains("native MLX"))
        XCTAssertEqual(try gate("--model", id, "--image", "a.png", "--reasoning-effort", "0.75").violations, [])
    }

    func testMuseGlimmerParsesNativeMultimodalReasoningContract() throws {
        let command = try TextChat.parse([
            "--model", MuseGlimmerResources.modelId,
            "--image", "/tmp/muse-glimmer-input.png",
            "--reasoning-effort", "1",
            "--prompt", "Inspect this interface",
        ])

        XCTAssertEqual(command.model, MuseGlimmerResources.modelId)
        XCTAssertEqual(command.image, "/tmp/muse-glimmer-input.png")
        XCTAssertEqual(command.reasoningEffort, 1)
        XCTAssertTrue(TextChat.backendDescription(for: command.model).contains("native MLX"))
        XCTAssertEqual(
            try gate("--model", command.model, "--image", "a.png", "--reasoning-effort", "1").violations, []
        )
        XCTAssertFalse(try gate("--model", command.model, "--response-format", "json_object").violations.isEmpty)
        XCTAssertEqual(
            try gate("--model", command.model, "--lora", "adapter.safetensors").violations,
            ["--lora is not supported by Muse Glimmer. It applies to Gemma 4, Gemma 4 12B vision, MedGemma 2 E4B, MedGemma 2 26B-A4B, Inkling 2 Mini, Laguna, Inkling-Small, LFM2.5 A1B 8-bit, Qwen3.8 and Qwen4."]
        )
    }

    func testQ38AcceptsContinuousReasoningEffort() throws {
        XCTAssertEqual(try gate("--model", Q35Resources.q38TwentySevenB4BitModelId, "--reasoning-effort", "0.5").violations, [])
        XCTAssertEqual(
            try gate("--model", Q35Resources.q38TwentySevenBModelId, "--reasoning-effort", "1.1").violations,
            ["--reasoning-effort 1.1 is not supported by Qwen3.8; use a value from 0 to 1."]
        )
    }

    /// Nemotron 3 Nano Omni's chat template reads `reasoning_budget`, not `reasoning_effort`.
    func testNemotronOmniStillRejectsReasoningEffort() throws {
        XCTAssertFalse(
            try gate("--model", NemotronOmniResources.modelID, "--reasoning-effort", "0.5").violations.isEmpty
        )
    }

    func testMuseGlimmerDFlashStatsAreMachineScannable() {
        let formatted = TextChat.formatMuseDFlashStats(MuseGlimmerDFlashStats(
            enabled: true,
            active: true,
            assistantModelPath: "/tmp/muse-assistant",
            speculativeTokens: 3,
            rounds: 4,
            draftedTokens: 12,
            acceptedTokens: 7,
            rejectedTokens: 2,
            fullAcceptanceRounds: 1,
            targetVerificationForwards: 4
        ))

        XCTAssertTrue(formatted.contains("muse_dflash=active"))
        XCTAssertTrue(formatted.contains("proposals=3"))
        XCTAssertTrue(formatted.contains("acceptance=58.3%"))
        XCTAssertTrue(formatted.contains("verify=4"))
    }

    func testNemotronParsesAndFormatsAdaptiveDSparkStats() throws {
        let command = try TextChat.parse([
            "--model", NemotronHResources.modelID,
            "--stats",
            "--prompt", "Design an actor queue",
        ])

        XCTAssertEqual(command.model, NemotronHResources.modelID)
        XCTAssertTrue(command.stats)
        XCTAssertTrue(TextChat.backendDescription(for: command.model).contains("native MLX"))
        XCTAssertFalse(try gate("--model", command.model, "--response-format", "json_object").violations.isEmpty)

        let formatted = TextChat.formatNemotronDSparkStats(NemotronHDSparkStats(
            enabled: true,
            active: false,
            speculativeTokens: 3,
            rounds: 2,
            draftedTokens: 6,
            acceptedDraftTokens: 2,
            rejectedDraftTokens: 2,
            targetVerificationForwards: 2,
            targetRecoveryForwards: 2,
            targetFallbackForwards: 57,
            adaptiveFallbacks: 1,
            reason: "draft acceptance fell below 67%"
        ))
        XCTAssertTrue(formatted.contains("dspark=fallback"))
        XCTAssertTrue(formatted.contains("block=3"))
        XCTAssertTrue(formatted.contains("acceptance=33.3%"))
        XCTAssertTrue(formatted.contains("fallback_forwards=57"))
        XCTAssertTrue(formatted.contains("adaptive_fallbacks=1"))

        let lfm2Formatted = TextChat.formatLFM2DSparkStats(LFM2DSparkStats(
            enabled: true,
            active: true,
            speculativeTokens: 9,
            rounds: 2,
            draftedTokens: 18,
            acceptedDraftTokens: 15,
            rejectedDraftTokens: 1,
            targetVerificationForwards: 2,
            targetRecoveryForwards: 1
        ))
        XCTAssertTrue(lfm2Formatted.contains("lfm25_dspark=active"))
        XCTAssertTrue(lfm2Formatted.contains("block=9"))
        XCTAssertTrue(lfm2Formatted.contains("acceptance=83.3%"))
        XCTAssertTrue(lfm2Formatted.contains("verification=2"))
    }

    func testTextChatBackendDescriptionIdentifiesGGUFModels() {
        let backend = TextChat.backendDescription(for: ModelResolver.ModelID.q36NanoGGUF.rawValue)

        XCTAssertEqual(backend, "llama.cpp/GGUF")
    }

    func testTextChatTTFTIncludesAllWorkBeforeFirstToken() throws {
        let timing = ChatTiming(
            loadSeconds: 1.0,
            prefillSeconds: 2.0,
            cacheConversionSeconds: 0.25,
            decodeSeconds: 3.0,
            firstTokenSeconds: 0.5
        )

        XCTAssertEqual(try XCTUnwrap(TextChat.ttftSeconds(for: timing)), 3.75, accuracy: 0.000_001)
        XCTAssertNil(TextChat.ttftSeconds(for: ChatTiming(firstTokenSeconds: nil)))
    }

    func testGemma4TurboDefaultsToTurboQuantKVCache() throws {
        let cmd = try TextChat.parse([
            "--prompt", "Say hello",
            "--model", Gemma4Resources.turboModelId,
        ])

        let quantization = try cmd.resolveGemma4KVCacheQuantization(for: Gemma4Resources.turboModelId)

        XCTAssertEqual(quantization.bits, Gemma4Resources.supportsDefaultTurboKVQuantization
            ? Gemma4Resources.defaultTurboKVBits : nil)
        XCTAssertEqual(quantization.scheme, Gemma4Resources.supportsDefaultTurboKVQuantization ? .turboquant : .uniform)
        XCTAssertEqual(quantization.groupSize, Gemma4Resources.defaultKVGroupSize)
        XCTAssertEqual(quantization.quantizedStart, Gemma4Resources.supportsDefaultTurboKVQuantization
            ? Gemma4Resources.defaultTurboQuantizedKVStart : Gemma4Resources.defaultQuantizedKVStart)
    }

    func testExplicitGemma4KVCacheOptionsOverrideTurboDefaults() throws {
        let cmd = try TextChat.parse([
            "--prompt", "Say hello",
            "--model", Gemma4Resources.turboModelId,
            "--kv-bits", "3.5",
            "--kv-quant-scheme", "turboquant",
            "--kv-group-size", "32",
            "--quantized-kv-start", "128",
        ])

        let quantization = try cmd.resolveGemma4KVCacheQuantization(for: Gemma4Resources.turboModelId)

        XCTAssertEqual(quantization.bits, 3.5)
        XCTAssertEqual(quantization.scheme, .turboquant)
        XCTAssertEqual(quantization.groupSize, 32)
        XCTAssertEqual(quantization.quantizedStart, 128)
    }

    func testGemma4TurboKVFlagsOverrideIndependently() throws {
        let cmd = try TextChat.parse([
            "--prompt", "Say hello",
            "--model", Gemma4Resources.turboModelId,
            "--kv-quant-scheme", "uniform",
            "--kv-group-size", "32",
            "--quantized-kv-start", "128",
        ])

        let quantization = try cmd.resolveGemma4KVCacheQuantization(for: Gemma4Resources.turboModelId)

        XCTAssertEqual(quantization.bits, Gemma4Resources.supportsDefaultTurboKVQuantization
            ? Gemma4Resources.defaultTurboKVBits : nil)
        XCTAssertEqual(quantization.scheme, .uniform)
        XCTAssertEqual(quantization.groupSize, 32)
        XCTAssertEqual(quantization.quantizedStart, 128)
    }

    func testGemma4PolarKVFlagsParse() throws {
        let cmd = try TextChat.parse([
            "--prompt", "Say hello",
            "--model", Gemma4Resources.turboModelId,
            "--kv-bits", "2",
            "--kv-quant-scheme", "polar",
        ])

        let quantization = try cmd.resolveGemma4KVCacheQuantization(for: Gemma4Resources.turboModelId)

        XCTAssertEqual(quantization.bits, 2)
        XCTAssertEqual(quantization.scheme, .polar)
    }

    func testCleanResponseRemovesCompletedThinkingBlock() throws {
        let cmd = try TextChat.parse([
            "--prompt", "Say hello",
        ])

        let cleaned = cmd.cleanResponse("<think>\nworking\n</think>\n4", showThinking: false)

        XCTAssertEqual(cleaned, "4")
    }

    func testCleanResponseRemovesDanglingThinkingBlock() throws {
        let cmd = try TextChat.parse([
            "--prompt", "Say hello",
        ])

        let cleaned = cmd.cleanResponse("<think>\nThe user asks for a short answer.", showThinking: false)

        XCTAssertEqual(cleaned, "")
    }

    func testTextChatThinkingFlagParsesAsTriState() throws {
        let unset = try TextChat.parse(["--prompt", "hi"])
        XCTAssertNil(unset.thinking)

        let enabled = try TextChat.parse(["--prompt", "hi", "--thinking"])
        XCTAssertEqual(enabled.thinking, true)

        let disabled = try TextChat.parse(["--prompt", "hi", "--no-thinking"])
        XCTAssertEqual(disabled.thinking, false)
    }

    func testTextChatSamplingOptionsDefaultToNilForModelResolution() throws {
        let cmd = try TextChat.parse(["--prompt", "hi"])
        XCTAssertNil(cmd.temperature)
        XCTAssertNil(cmd.topP)
        XCTAssertNil(cmd.topK)
        XCTAssertNil(cmd.minP)

        let explicit = try TextChat.parse([
            "--prompt", "hi",
            "--temperature", "0.2",
            "--top-p", "0.8",
            "--top-k", "40",
            "--min-p", "0.05",
        ])
        XCTAssertEqual(explicit.temperature, 0.2)
        XCTAssertEqual(explicit.topP, 0.8)
        XCTAssertEqual(explicit.topK, 40)
        XCTAssertEqual(explicit.minP, 0.05)
    }

    func testQwenAgentAndQ38LanesDefaultToThinkingAndRecommendedSampling() {
        XCTAssertTrue(Q35Resources.thinkingDefault(forModelId: Q35Resources.ornith35BMLXModelId))
        XCTAssertTrue(Q35Resources.thinkingDefault(forModelId: Q35Resources.ornith35BMLX4BitModelId))
        XCTAssertTrue(Q35Resources.thinkingDefault(forModelId: Q35Resources.ornith35BVisionModelId))
        XCTAssertTrue(Q35Resources.thinkingDefault(forModelId: Q35Resources.ornith9BModelId))
        XCTAssertTrue(Q35Resources.thinkingDefault(forModelId: Q35Resources.q38TwentySevenBModelId))
        XCTAssertTrue(Q35Resources.thinkingDefault(forModelId: Q35Resources.q38TwentySevenB4BitModelId))
        XCTAssertFalse(Q35Resources.thinkingDefault(forModelId: Q35Resources.q36NanoModelId))
        XCTAssertFalse(Q35Resources.thinkingDefault(forModelId: Gemma4Resources.twelveB4BitModelId))

        let sampling = Q35Resources.recommendedSampling(forModelId: Q35Resources.ornith35BMLXModelId)
        XCTAssertEqual(sampling?.temperature, 1.0)
        XCTAssertEqual(sampling?.topP, 0.95)
        XCTAssertEqual(sampling?.topK, 20)
        XCTAssertEqual(
            Q35Resources.recommendedSampling(forModelId: Q35Resources.ornith35BMLX4BitModelId),
            sampling
        )
        XCTAssertEqual(
            Q35Resources.recommendedSampling(forModelId: Q35Resources.ornith35BVisionModelId),
            sampling
        )
        let q38Sampling = Q35Resources.recommendedSampling(forModelId: Q35Resources.q38TwentySevenBModelId)
        XCTAssertEqual(q38Sampling?.temperature, 1.0)
        XCTAssertEqual(q38Sampling?.topP, 0.95)
        XCTAssertEqual(q38Sampling?.topK, 20)
        XCTAssertEqual(
            Q35Resources.recommendedSampling(forModelId: Q35Resources.q38TwentySevenB4BitModelId),
            q38Sampling
        )
        XCTAssertNil(Q35Resources.recommendedSampling(forModelId: Q35Resources.q36NanoModelId))
    }

    func testBonsaiParsesLongContextAndFourBitKVCache() throws {
        let cmd = try TextChat.parse([
            "--prompt", "Summarize this repository",
            "--model", Q35Resources.bonsai27B1BitModelId,
            "--context-size", "262144",
            "--kv-bits", "4",
        ])

        XCTAssertEqual(cmd.model, Q35Resources.bonsai27B1BitModelId)
        XCTAssertEqual(cmd.contextSize, Q35Resources.bonsai27B1BitContextLength)
        XCTAssertEqual(try cmd.resolveKVCacheMode(for: .q35VL), .affine4)
        XCTAssertEqual(try gate("--model", cmd.model, "--kv-bits", "4.0").violations, [])
        XCTAssertTrue(Q35Resources.thinkingDefault(forModelId: cmd.model))
        XCTAssertEqual(Q35Resources.recommendedSampling(forModelId: cmd.model)?.temperature, 0.7)
        XCTAssertEqual(Q35Resources.recommendedSampling(forModelId: cmd.model)?.topP, 0.95)
        XCTAssertEqual(Q35Resources.recommendedSampling(forModelId: cmd.model)?.topK, 20)
        XCTAssertEqual(Q35Resources.defaultContextLength(forModelId: cmd.model), 262_144)
    }

    func testQ35RejectsUnsupportedKVCacheWidth() throws {
        let cmd = try TextChat.parse([
            "--prompt", "hello",
            "--model", Q35Resources.bonsai27B1BitModelId,
            "--kv-bits", "3",
        ])

        XCTAssertEqual(cmd.kvBits, 3)
        XCTAssertEqual(
            try gate("--model", cmd.model, "--kv-bits", "3").violations,
            ["--kv-bits 3 is not supported by Qwen3.6 vision; use 4 or 8."]
        )
        XCTAssertEqual(
            try gate("--model", cmd.model, "--kv-bits", "4", "--kv-group-size", "32").violations,
            ["--kv-group-size is not supported by Qwen3.6 vision. It applies to Gemma 4, Gemma 4 12B vision, Salesforce SOV-Omni-1-Mini, MedGemma 2 E4B and MedGemma 2 26B-A4B."]
        )
    }

    func testMedGemmaAttachmentsMatchTheCheckpoint() throws {
        let e4b = try gate("--model", "vision-chat-medgemma-2-e4b-4bit", "--audio", "clip.wav", "--video", "clip.mov")
        XCTAssertEqual(e4b.family, "medgemma-2-e4b")
        XCTAssertTrue(e4b.violations.isEmpty)
        XCTAssertTrue(e4b.warnings.isEmpty)

        let a4b = try gate("--model", "vision-chat-medgemma-2-26b-a4b-4bit", "--video", "clip.mov")
        XCTAssertEqual(a4b.family, "medgemma-2-26b-a4b")
        XCTAssertTrue(a4b.violations.isEmpty)
        XCTAssertTrue(a4b.warnings.isEmpty)
        XCTAssertFalse(try gate("--model", "vision-chat-medgemma-2-26b-a4b-4bit", "--audio", "clip.wav").violations.isEmpty)
    }

    /// Inkling and LFM2.5 build affine caches from the request's KV mode, like the Qwen family.
    func testInklingAndLFM2ReceiveTheAffineKVCacheMode() throws {
        for (model, family) in [(InklingResources.modelID, ChatFamily.inkling), (LFM2Resources.denseModelId, .lfm2),
                                (LFM2Resources.visionModelId, .lfm2VL)] {
            let cmd = try TextChat.parse(["--prompt", "hello", "--model", model, "--kv-bits", "8"])
            XCTAssertEqual(try cmd.resolveKVCacheMode(for: family), .affine8, model)
            let request = try cmd.resolvedChatRequest(modelID: model, messages: [ChatMessage(role: .user, content: "hello")])
            XCTAssertEqual(request.kvCacheMode, .affine8, model)
        }
        let lfm2 = LFM2Resources.denseModelId
        XCTAssertEqual(try gate("--model", lfm2, "--kv-bits", "4").warnings, [])
        XCTAssertEqual(
            try gate("--model", lfm2, "--kv-bits", "4", "--kv-group-size", "32").warnings,
            ["--kv-group-size has no effect with LFM2.5. It applies to Gemma 4, Gemma 4 12B vision, Salesforce SOV-Omni-1-Mini, MedGemma 2 E4B and MedGemma 2 26B-A4B."]
        )
        let gemma = try TextChat.parse(["--prompt", "hello", "--model", Gemma4Resources.nanoModelId, "--kv-bits", "4"])
        XCTAssertNil(try gemma.resolveKVCacheMode(for: .gemma4), "Gemma 4 takes its own quantization settings")
    }

    /// Before the KV plumbing, Inkling and LFM2.5 accepted any width and a scheme alone as no-ops.
    /// They still run, with a warning and a full-precision cache.
    func testInklingAndLFM2KeepRunningOtherKVOptionsWithoutEffect() throws {
        for (model, family, title) in [(InklingResources.modelID, ChatFamily.inkling, "Inkling-Small"),
                                        (LFM2Resources.denseModelId, .lfm2, "LFM2.5"),
                                        (LFM2Resources.visionModelId, .lfm2VL, "LFM2.5-VL")] {
            let width = try gate("--model", model, "--kv-bits", "3")
            XCTAssertEqual(width.violations, [], model)
            XCTAssertEqual(width.warnings, ["--kv-bits 3 has no effect with \(title); use 4 or 8."])
            let threeBit = try TextChat.parse(["--prompt", "hello", "--model", model, "--kv-bits", "3"])
            XCTAssertNil(try threeBit.resolveKVCacheMode(for: family), model)
            let request = try threeBit.resolvedChatRequest(modelID: model, messages: [ChatMessage(role: .user, content: "hello")])
            XCTAssertNil(request.kvCacheMode, model)

            let scheme = try gate("--model", model, "--kv-quant-scheme", "polar")
            XCTAssertEqual(scheme.violations, [], model)
            XCTAssertEqual(scheme.warnings, [
                "--kv-quant-scheme has no effect with \(title). It applies to Gemma 4, Gemma 4 12B vision, Salesforce SOV-Omni-1-Mini, MedGemma 2 E4B, MedGemma 2 26B-A4B, "
                    + "Qwen3.6 text, Qwen3.6 vision, Qwen3.8, Qwen4 and Bonsai 2.5."
            ])
            let schemeOnly = try TextChat.parse(["--prompt", "hello", "--model", model, "--kv-quant-scheme", "uniform"])
            XCTAssertNil(try schemeOnly.resolveKVCacheMode(for: family), model)
        }
    }

    func testQwenKVSchemeStillNeedsAWidth() throws {
        let cmd = try TextChat.parse([
            "--prompt", "hello", "--model", Q35Resources.q36NanoModelId, "--kv-quant-scheme", "uniform"
        ])
        XCTAssertThrowsError(try cmd.resolveKVCacheMode(for: .q35)) { error in
            XCTAssertTrue(String(describing: error).contains("require --kv-bits 4 or --kv-bits 8"))
        }
    }

    /// Images on a text-only checkpoint failed after the load; the gate refuses them first. Where
    /// the runtime never reads them they only warn.
    func testTextChatGateScopesImagesByCheckpoint() throws {
        for model in [Gemma4Resources.twelveB4BitModelId, InklingResources.modelID, LFM2Resources.denseModelId, Q35Resources.q36NanoModelId] {
            XCTAssertEqual(try gate("--model", model, "--image", "a.png").violations.count, 1, model)
        }
        for model in [Gemma4Resources.visionTwelveBModelId, LFM2Resources.visionModelId, Q35Resources.bonsai2ModelId,
                      Q35Resources.bonsai2TwoBModelId, Q35Resources.bonsai2FourBModelId,
                      Q35Resources.bonsai2NineBModelId, Q35Resources.bonsai25ModelId,
                      NemotronOmniResources.modelID, NemotronBoltResources.modelID] {
            let report = try gate("--model", model, "--image", "a.png")
            XCTAssertEqual(report.violations, [], model)
            XCTAssertEqual(report.warnings, [], model)
        }
        XCTAssertEqual(
            try gate("--model", NemotronHResources.modelID, "--image", "a.png").warnings,
            ["--image has no effect with Nemotron 3.5 Lightning. It applies to Gemma 4 12B vision, MedGemma 2 E4B, MedGemma 2 26B-A4B, NemoChonk Nano Preview, Inkling 2 Small, Inkling 2 Mini, Inkling 2 Mini Base, Muse Glimmer, Nemotron 3.5 Bolt, Nemotron 3 Nano Omni, LFM2.5-VL, LFM3-VL, Qwen3.6 vision, Qwen3.8, Qwen4 and Bonsai 2.5."]
        )
    }

    func testBonsai25OptionsAndPinnedSamplingDefaults() throws {
        let model = Q35Resources.bonsai25ModelId
        let options = ["--model", model, "--reasoning-effort", "0.5", "--seed", "7",
                       "--kv-bits", "4", "--kv-quant-scheme", "uniform"]
        let report = try XCTUnwrap(CLICapabilityGate.evaluate(commandLine: ["text", "chat", "--prompt", "hi"] + options)).report
        XCTAssertTrue(report.violations.isEmpty)
        XCTAssertFalse(try gate("--model", model, "--kv-bits", "3").violations.isEmpty)
        let cmd = try TextChat.parse(["--prompt", "hello"] + options)
        let request = try cmd.resolvedChatRequest(modelID: model, messages: [ChatMessage(role: .user, content: "hello")])
        XCTAssertEqual(request.reasoningEffort, 0.5)
        XCTAssertEqual(request.temperature, 1)
        XCTAssertEqual(request.topP, 0.95)
        XCTAssertEqual(request.topK, 20)
        XCTAssertEqual(request.minP, 0)
        XCTAssertEqual(request.kvCacheMode, .affine4)
        XCTAssertTrue(request.showThinking)
    }

    func testTextChatGateDefaultsAndExcludedModels() throws {
        let blank = try gate()
        XCTAssertNotNil(blank.family)
        XCTAssertEqual(blank.source, .defaultModel)
        // --model-root locates weights; the family still comes from the default model.
        XCTAssertEqual(try gate("--model", Gemma4Resources.nanoModelId,
            "--model-root", "/tmp/weights", "--image", "a.png").violations.count, 1)
        XCTAssertEqual(
            try gate("--model", "text-agent-deepseek-v4-flash").violations,
            ["text-agent-deepseek-v4-flash can't run text chat: DeepSeek V4 Flash runs on its llama.cpp server; use `api serve` or `agent start`."]
        )
        XCTAssertEqual(try gate("--model", "text-chat-mebot").source, .excluded)
        XCTAssertEqual(try gate("--model", "text-chat-lfm25-a1b-dspark").source, .excluded)
    }
}

private final class TextOutputRecorder: @unchecked Sendable {
    private let lock = NSLock()
    private var text = ""

    var value: String {
        lock.lock()
        defer { lock.unlock() }
        return text
    }

    func write(_ value: String) {
        lock.lock()
        defer { lock.unlock() }
        text += value
    }
}
