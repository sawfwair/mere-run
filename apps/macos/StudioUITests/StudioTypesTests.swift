@testable import StudioKit
@testable import StudioUI
import MereRunContract
import XCTest

final class StudioTypesTests: XCTestCase {
    func testEveryLocalAdvancedTemplateIsBackedByTheSharedCLIContract() throws {
        for template in CommandCatalog.templates {
            if template.externalURL != nil || template.id == .custom {
                XCTAssertNil(template.id.capabilityID)
                continue
            }
            let capabilityID = try XCTUnwrap(
                template.id.capabilityID,
                "\(template.id) must declare a shared capability id"
            )
            let capability = try XCTUnwrap(
                MereRunCapabilityCatalog.command(id: capabilityID),
                "\(template.id) references missing capability \(capabilityID)"
            )
            let arguments = template.arguments(from: template.defaultDraft(), source: .contract)
            XCTAssertEqual(
                Array(arguments.prefix(capability.command.count)),
                capability.command,
                "\(template.id) command path drifted"
            )
            let declared = Set(capability.options.map(\.flag))
            for flag in arguments.compactMap(Self.flagName) {
                XCTAssertTrue(
                    declared.contains(flag),
                    "\(template.id) emits undeclared default flag \(flag)"
                )
            }
        }
    }

    /// The flag an argument spells: `--flag` and the joined `--flag=value` (how `ArgumentBuilder`
    /// passes a negative number) both read as `--flag`; a value reads as nil.
    private static func flagName(_ argument: String) -> String? {
        guard argument.hasPrefix("--") else { return nil }
        return argument.split(separator: "=", maxSplits: 1).first.map(String.init)
    }

    func testAppUtilityCommandsAreBackedByTheSharedCLIContract() throws {
        let fixtures: [(String, [String])] = [
            ("guide", ["guide", "--list", "--json"]),
            ("guide", ["guide", "--list-models", "--json"]),
            ("guide", ["guide", "--model", "image-klein-9b", "--json"]),
            ("guide", ["guide", "music", "generate", "--json"]),
            (
                "config.set",
                ["config", "set", "hf-token", "--from-env", "MERERUN_CONFIG_VALUE"]
            ),
            ("config.get", ["config", "get", "hf-endpoint", "--reveal"]),
            ("config.unset", ["config", "unset", "hf-token"]),
            ("config.list", ["config", "list"]),
            ("config.path", ["config", "path"]),
            ("catalog.resolve", ["catalog", "resolve", "--json", "--", "vision", "caption", "photo.png"]),
        ]

        for (capabilityID, arguments) in fixtures {
            let capability = try XCTUnwrap(MereRunCapabilityCatalog.command(id: capabilityID))
            XCTAssertEqual(Array(arguments.prefix(capability.command.count)), capability.command)
            let declared = Set(capability.options.map(\.flag))
            // Everything after `--` is a value (`catalog resolve` takes a whole command line).
            for flag in arguments.prefix(while: { $0 != "--" }).compactMap(Self.flagName) {
                XCTAssertTrue(
                    declared.contains(flag),
                    "\(capabilityID) app utility emits undeclared flag \(flag)"
                )
            }
        }
    }

    func testEverySharedCLICapabilityHasAnAppOwnedSurface() {
        let templateCapabilityIDs = Set(
            CommandCatalog.templates.compactMap(\.id.capabilityID)
        )
        let appUtilityCapabilityIDs: Set<String> = [
            "guide",
            "config.set",
            "config.get",
            "config.unset",
            "config.list",
            "config.path",
            "catalog.resolve",
        ]
        let appCapabilityIDs = templateCapabilityIDs.union(appUtilityCapabilityIDs)
        let sharedCapabilityIDs = Set(
            MereRunCapabilityCatalog.document.commands.map(\.id)
        )

        XCTAssertEqual(
            appCapabilityIDs,
            sharedCapabilityIDs,
            """
            The shared CLI/App contract drifted. Add a typed App surface for every new shared \
            capability, and remove stale App mappings when a capability is retired.
            """
        )
    }

    func testStudioModesMapToPublicTemplates() {
        XCTAssertEqual(StudioMode.createImage.defaultTemplateID, .imageGenerate)
        XCTAssertEqual(StudioMode.chat.defaultTemplateID, .textChat)
        XCTAssertEqual(StudioMode.code.defaultTemplateID, .textCode)
        XCTAssertEqual(StudioMode.speak.defaultTemplateID, .speechSynthesize)
        XCTAssertEqual(StudioMode.listen.defaultTemplateID, .speechTranscribe)
        XCTAssertEqual(StudioMode.readImage.defaultTemplateID, .visionInspect)
        XCTAssertEqual(StudioMode.findObjects.defaultTemplateID, .visionGround)
        XCTAssertEqual(StudioMode.segment.defaultTemplateID, .visionSegment)
        XCTAssertEqual(StudioMode.track.defaultTemplateID, .visionTrack)
        XCTAssertEqual(StudioMode.music.defaultTemplateID, .musicGenerate)
        XCTAssertEqual(StudioMode.video.defaultTemplateID, .videoGenerate)
    }

    func testRealtimeMusicSurfaceDoesNotReuseAnACEStepModel() {
        XCTAssertEqual(
            StudioRealtimeMusicView.preferredModel(from: "music-acestep-xl-turbo"),
            "music-magenta-rt2-small"
        )
        XCTAssertEqual(
            StudioRealtimeMusicView.preferredModel(from: "music-magenta-rt2-medium"),
            "music-magenta-rt2-medium"
        )
    }

    func testCodeStudioDefaultsUsePublicModelID() throws {
        let codeTemplate = try XCTUnwrap(CommandCatalog.template(id: .textCode))
        XCTAssertEqual(codeTemplate.defaultModel, StudioCodeDefaults.fallbackModelID)

        var draft = StudioDraft()
        draft.reset(for: .code)
        XCTAssertEqual(draft.model, StudioCodeDefaults.fallbackModelID)
        XCTAssertEqual(StudioCommandAdapter.requiredModel(for: .code, draft: draft, source: .contract), StudioCodeDefaults.fallbackModelID)
    }

    func testChatStudioDefaultsToStreamingOutput() throws {
        let chatTemplate = try XCTUnwrap(CommandCatalog.template(id: .textChat))
        let draft = chatTemplate.defaultDraft()

        XCTAssertTrue(draft.stream)
        XCTAssertTrue(chatTemplate.arguments(from: draft, source: .contract).contains("--stream"))
    }

    func testChatBuildsVisionAndToolLoopFlags() throws {
        let template = try XCTUnwrap(CommandCatalog.template(id: .textChat))
        var draft = template.defaultDraft()
        // The text-only Gemma default takes no image; its vision sibling does.
        XCTAssertFalse(template.arguments(from: { var text = draft; text.imagePath = "/tmp/in.png"; return text }(), source: .contract).contains("--image"))
        draft.model = "vision-chat-gemma4-12b"
        draft.imagePath = "/tmp/in.png"
        draft.tools = "write_file,shell_exec"
        draft.toolLoop = true
        draft.allowShellExec = true
        draft.sandboxDir = "/tmp/box"
        let args = template.arguments(from: draft, source: .contract)
        assertPair(args, "--image", "/tmp/in.png")
        assertPair(args, "--tools", "write_file,shell_exec")
        assertPair(args, "--sandbox-dir", "/tmp/box")
        XCTAssertTrue(args.contains("--tool-loop"))
        XCTAssertTrue(args.contains("--allow-shell-exec"))
    }

    func testChatUsesALocalCheckpointWithTheSelectedRuntime() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
            .appendingPathComponent("Local Checkpoint", isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder.deletingLastPathComponent()) }
        var draft = StudioDraft.baseline(for: .chat)
        draft.model = "vision-chat-q38-27b"
        draft.prompt = "Hello"
        XCTAssertEqual(
            StudioCommandAdapter.capabilityRequirement(for: .chat, draft: draft, source: .contract),
            .managedModel(draft.model)
        )

        draft.chatCheckpointFolder = folder.path
        let request = try StudioCommandAdapter.makeRequest(mode: .chat, draft: draft, source: .contract)
        let arguments = request.template.arguments(from: request.draft, source: .contract)
        assertPair(arguments, "--model", draft.model)
        assertPair(arguments, "--model-root", folder.path)
        XCTAssertTrue(arguments.contains("--require-installed"))
        XCTAssertNil(StudioCommandAdapter.capabilityRequirement(for: .chat, draft: draft, source: .contract))
        XCTAssertNil(try StudioCommandAdapter.pullRequest(for: .chat, draft: draft, source: .contract))

        let missingFolder = folder.appendingPathComponent("missing").path
        draft.chatCheckpointFolder = missingFolder
        XCTAssertThrowsError(try StudioCommandAdapter.makeRequest(mode: .chat, draft: draft, source: .contract)) { error in
            XCTAssertEqual(error as? StudioCommandError, .checkpointFolderUnavailable(missingFolder))
        }
    }

    func testChatOmitsVisionAndToolFlagsByDefault() throws {
        let template = try XCTUnwrap(CommandCatalog.template(id: .textChat))
        let args = template.arguments(from: template.defaultDraft(), source: .contract)
        XCTAssertFalse(args.contains("--image"))
        XCTAssertFalse(args.contains("--tools"))
        XCTAssertFalse(args.contains("--tool-loop"))
        XCTAssertFalse(args.contains("--allow-shell-exec"))
        XCTAssertFalse(args.contains("--min-p"), "Omitting min-p preserves managed-model defaults")
    }

    func testInklingChatAndTrainingExposeFamilyReasoningWithoutOverridingTargets() throws {
        let chat = try XCTUnwrap(CommandCatalog.template(id: .textChat))
        var chatDraft = chat.defaultDraft()
        chatDraft.model = "text-chat-inkling-small"
        chatDraft.reasoningEffort = 0.2
        assertPair(chat.arguments(from: chatDraft, source: .contract), "--reasoning-effort", "0.2")

        let training = try XCTUnwrap(CommandCatalog.template(id: .textTrainLoRA))
        var trainingDraft = training.defaultDraft()
        trainingDraft.model = "text-chat-inkling-small"
        trainingDraft.inputPath = "/tmp/train.jsonl"
        trainingDraft.outputPath = "/tmp/inkling.safetensors"
        trainingDraft.reasoningEffort = 0.35
        let trainingArgs = training.arguments(from: trainingDraft, source: .contract)
        assertPair(trainingArgs, "--reasoning-effort", "0.35")
        XCTAssertFalse(
            trainingArgs.contains("--target-modules"),
            "The CLI must select Inkling's attention, MLP, expert, shared-outer, and unembedding defaults."
        )

        trainingDraft.targetModules = "q_proj,v_proj"
        assertPair(training.arguments(from: trainingDraft, source: .contract), "--target-modules", "q_proj,v_proj")
    }

    func testChatBuildsJSONLoRAKVPreflightAndToolPermissionFlags() throws {
        let template = try XCTUnwrap(CommandCatalog.template(id: .textChat))
        var draft = template.defaultDraft()
        draft.responseFormat = .jsonObject
        draft.thinkingMode = .hide
        draft.contextSize = 262_144
        draft.topK = 20
        draft.kvBits = 4
        draft.kvQuantScheme = "polar"
        draft.kvGroupSize = 64
        draft.quantizedKVStart = 1_024
        draft.modelRoot = "/tmp/model"
        draft.loraPath = "adapter-assistant"
        draft.loraScale = 0.75
        draft.allowAbsoluteToolPaths = true
        draft.autoApproveTools = true
        draft.preflight = true
        draft.json = true
        draft.requireInstalled = true

        let args = template.arguments(from: draft, source: .contract)
        assertPair(args, "--response-format", "json_object")
        assertPair(args, "--context-size", "262144")
        XCTAssertFalse(args.contains("--top-k"), "Gemma 4 samples without top-k, so Studio leaves it off")
        assertPair(args, "--kv-bits", "4")
        assertPair(args, "--kv-quant-scheme", "polar")
        assertPair(args, "--kv-group-size", "64")
        assertPair(args, "--quantized-kv-start", "1024")
        assertPair(args, "--model-root", "/tmp/model")
        assertPair(args, "--lora", "adapter-assistant")
        assertPair(args, "--lora-scale", "0.75")
        XCTAssertTrue(args.contains("--no-thinking"))
        XCTAssertTrue(args.contains("--allow-absolute-tool-paths"))
        XCTAssertTrue(args.contains("--auto-approve-tools"))
        XCTAssertTrue(args.contains("--preflight"))
        XCTAssertTrue(args.contains("--json"))
        XCTAssertTrue(args.contains("--require-installed"))
        XCTAssertFalse(args.contains("--thinking"))
    }

    func testTextAppArgumentsAreDeclaredBySharedCapabilityContract() throws {
        let fixtures: [(CommandTemplateID, String, (inout CommandDraft) -> Void)] = [
            (.textChat, "text.chat", {
                $0.responseFormat = .jsonObject
                $0.thinkingMode = .show
                $0.minP = 0.02
                $0.loraPath = "/tmp/chat.safetensors"
                $0.preflight = true
                $0.json = true
            }),
            (.textCode, "text.code", { $0.minP = 0.05 }),
            (.textEmbed, "text.embed", { _ in }),
            (.textAnonymize, "text.anonymize", {
                $0.replacement = "<{label}:{index}>"
                $0.all = true
            }),
            (.textTrainLoRA, "text.train-lora", {
                $0.inputPath = "/tmp/train.jsonl"
                $0.evalPath = "/tmp/eval.jsonl"
                $0.dryRun = true
                $0.visualize = true
                $0.json = true
            })
        ]

        for (templateID, capabilityID, mutate) in fixtures {
            let template = try XCTUnwrap(CommandCatalog.template(id: templateID))
            var draft = template.defaultDraft()
            mutate(&draft)
            XCTAssertNil(template.validationMessage(for: draft, source: .contract), "\(templateID) should validate")
            let arguments = template.arguments(from: draft, source: .contract)
            let capability = try XCTUnwrap(MereRunCapabilityCatalog.command(id: capabilityID))
            XCTAssertEqual(Array(arguments.prefix(capability.command.count)), capability.command)
            let declared = Set(capability.options.map(\.flag))
            for flag in arguments.compactMap(Self.flagName) {
                XCTAssertTrue(declared.contains(flag), "\(templateID) emitted undeclared flag \(flag)")
            }
        }
    }

    func testNewAdvancedTemplatesBuildExpectedCommands() throws {
        func args(_ id: CommandTemplateID, _ mutate: (inout CommandDraft) -> Void = { _ in }) throws -> [String] {
            let template = try XCTUnwrap(CommandCatalog.template(id: id))
            var draft = template.defaultDraft()
            mutate(&draft)
            return template.arguments(from: draft, source: .contract)
        }
        XCTAssertEqual(try args(.musicAnalyze) { $0.inputPath = "/a.wav" }.prefix(3).map { $0 }, ["music", "analyze", "/a.wav"])
        XCTAssertEqual(try args(.musicTranscribe) { $0.inputPath = "/a.wav" }.prefix(3).map { $0 }, ["music", "transcribe", "/a.wav"])
        XCTAssertEqual(try args(.musicSeparate) { $0.inputPath = "/a.wav" }.prefix(3).map { $0 }, ["music", "separate", "/a.wav"])
        XCTAssertEqual(try args(.audioEnhance) { $0.inputPath = "/a.wav" }.prefix(3).map { $0 }, ["audio", "enhance", "/a.wav"])
        XCTAssertEqual(
            try args(.audioGenerate) { $0.prompt = "ocean surf" }.prefix(3).map { $0 },
            ["audio", "generate", "ocean surf"]
        )
        XCTAssertEqual(
            try args(.videoRetake) {
                $0.prompt = "new movement"
                $0.inputPath = "/source.mp4"
            }.prefix(3).map { $0 },
            ["video", "retake", "new movement"]
        )
        XCTAssertEqual(
            try args(.videoDubIt) {
                $0.prompt = "new scene"
                $0.inputPath = "/reference.mp4"
                $0.loraPath = "/dub-it.safetensors"
            }.prefix(3).map { $0 },
            ["video", "dub-it", "new scene"]
        )
        XCTAssertEqual(try args(.musicRealtime).prefix(2).map { $0 }, ["music", "realtime"])
        XCTAssertFalse(try args(.musicRealtime).contains("--no-play"))
        XCTAssertTrue(try args(.musicRealtime) { $0.musicPlay = false }.contains("--no-play"))
        XCTAssertEqual(
            try args(.musicTrainAdapter) {
                $0.inputPath = "/dataset.jsonl"
                $0.outputPath = "/adapter.safetensors"
            }.prefix(2).map { $0 },
            ["music", "train-adapter"]
        )
        XCTAssertEqual(try args(.musicServe).prefix(2).map { $0 }, ["music", "serve"])
        XCTAssertEqual(try args(.sfxAEEncode) { $0.inputPath = "/a.wav" }.prefix(3).map { $0 }, ["sfx", "ae", "encode"])
        XCTAssertEqual(try args(.sfxAEDecode) { $0.inputPath = "/a.npy" }.prefix(3).map { $0 }, ["sfx", "ae", "decode"])
        XCTAssertEqual(try args(.sfxClapScore) { $0.prompt = "door"; $0.inputPath = "/a.wav" }.prefix(3).map { $0 }, ["sfx", "clap", "score"])
        XCTAssertEqual(try args(.sfxConditionText) { $0.prompt = "door" }.prefix(3).map { $0 }, ["sfx", "condition", "text"])
        XCTAssertEqual(try args(.modelBenchmark).prefix(3).map { $0 }, ["model", "benchmark", "q36-mtp"])
        XCTAssertEqual(
            try args(.modelBenchmarkLagunaDFlash).prefix(3).map { $0 },
            ["model", "benchmark", "laguna-dflash"]
        )
        XCTAssertEqual(
            try args(.modelBenchmarkParakeetCoreML) {
                $0.inputPath = "/tmp/audio.wav"
                $0.modelRoot = "/tmp/parakeet-coreml"
            }.prefix(3).map { $0 },
            ["model", "benchmark", "parakeet-coreml"]
        )
        XCTAssertEqual(try args(.modelOptimize).prefix(2).map { $0 }, ["model", "optimize"])
        XCTAssertEqual(try args(.pluginList).prefix(2).map { $0 }, ["plugin", "list"])
        XCTAssertEqual(
            try args(.pluginInstall) {
                $0.prompt = "mere-runpod"
                $0.all = true
                $0.force = true
            },
            ["plugin", "install", "mere-runpod", "--yes", "--force"]
        )
        XCTAssertEqual(try args(.pluginDoctor) { $0.prompt = "mere-runpod" }, ["plugin", "doctor", "mere-runpod"])
        XCTAssertEqual(try args(.openWebui).prefix(2).map { $0 }, ["open-webui", "quickstart"])
    }

    func testLagunaSurfacesUseManagedEngineAndValidateBenchmarkCheckpoints() throws {
        XCTAssertEqual(
            StudioChatDefaults.servingEngine(for: "text-chat-laguna-s-2-1"),
            "text-chat-laguna"
        )

        for id in [CommandTemplateID.apiServe, .openWebui] {
            let template = try XCTUnwrap(CommandCatalog.template(id: id))
            var draft = template.defaultDraft()
            draft.engine = "text-chat-laguna"
            assertPair(template.arguments(from: draft, source: .contract), "--engine", "text-chat-laguna")
        }

        let benchmark = try XCTUnwrap(CommandCatalog.template(id: .modelBenchmarkLagunaDFlash))
        var draft = benchmark.defaultDraft()
        XCTAssertNotNil(benchmark.validationMessage(for: draft, source: .contract))
        draft.modelRoot = "/tmp/laguna"
        XCTAssertNotNil(benchmark.validationMessage(for: draft, source: .contract))
        draft.secondaryText = "/tmp/laguna-dflash"
        XCTAssertNil(benchmark.validationMessage(for: draft, source: .contract))
        let arguments = benchmark.arguments(from: draft, source: .contract)
        assertPair(arguments, "--laguna-path", "/tmp/laguna")
        assertPair(arguments, "--laguna-dflash-path", "/tmp/laguna-dflash")
        assertPair(arguments, "--min-p", "0.02")
        XCTAssertTrue(arguments.contains("--json"))
    }

    func testSetupModelsSpeechSFXAndServerArgumentsAreContractDeclared() throws {
        let fixtures: [(CommandTemplateID, String, (inout CommandDraft) -> Void)] = [
            (.setup, "setup", {
                $0.dryRun = true
                $0.piPath = "/tmp/pi"
            }),
            (.agentOnboard, "agent.onboard", {
                $0.force = true
                $0.all = true
                $0.stream = true
                $0.quiet = true
            }),
            (.agentStatus, "agent.status", {
                $0.piPath = "/tmp/pi"
                $0.json = true
            }),
            (.agentInstallPi, "agent.install-pi", { $0.force = true }),
            (.agentStart, "agent.start", {
                $0.piPath = "/tmp/pi"
                $0.stream = true
                $0.force = true
                $0.noBootstrap = true
                $0.quiet = true
            }),
            (.modelList, "model.list", { _ in }),
            (.modelCapabilities, "model.capabilities", {
                $0.all = true
                $0.force = true
                $0.json = true
            }),
            (.modelPull, "model.pull", {
                $0.preflight = true
                $0.json = true
                $0.acceptModelLicense = true
            }),
            (.modelInfo, "model.info", {
                $0.all = true
                $0.force = true
            }),
            (.modelRemove, "model.remove", {
                $0.force = true
                $0.modelKeepCache = true
                $0.modelRemovalJSON = true
            }),
            (.modelRepairManifests, "model.repair-manifests", { $0.force = true }),
            (.modelOptimize, "model.optimize", {
                $0.model = "video-minimax-h3-fl2va-mlx"
                $0.force = true
                $0.json = true
            }),
            (.modelBenchmark, "model.benchmark.q36-mtp", {
                $0.modelRoot = "/tmp/model"
                $0.prompt = "Benchmark"
                $0.benchmarkPromptFile = "/tmp/prompt.txt"
                $0.benchmarkPromptRepeatValues = "50,150"
                $0.benchmarkDecodeTokenValues = "32,128"
                $0.benchmarkTemperatureValues = "0,0.7"
                $0.benchmarkMTPBlockSize = "4"
                $0.json = true
            }),
            (.modelBenchmarkLagunaDFlash, "model.benchmark.laguna-dflash", {
                $0.modelRoot = "/tmp/laguna"
                $0.secondaryText = "/tmp/laguna-dflash"
                $0.prompt = "Benchmark"
                $0.benchmarkPromptFile = "/tmp/prompt.txt"
                $0.benchmarkConcurrencyValues = "1,2,4"
                $0.benchmarkMixedFixtures = true
                $0.benchmarkIncludeAutomatic = true
                $0.benchmarkLogResponses = true
            }),
            (.modelBenchmarkParakeetCoreML, "model.benchmark.parakeet-coreml", {
                $0.inputPath = "/tmp/audio.wav"
                $0.modelRoot = "/tmp/parakeet-coreml"
                $0.benchmarkWarmupRepetitions = 2
                $0.benchmarkRepetitions = 5
                $0.language = "en"
                $0.json = true
            }),
            (.speechSynthesize, "speech.synthesize", {
                $0.stream = true
                $0.voiceMode = "clone"
                $0.voiceProfile = "narrator"
            }),
            (.speechTranscribe, "speech.transcribe", {
                $0.inputPath = "/tmp/voice.wav"
                $0.stream = true
                $0.speechInputFormat = "pcm-s16le"
                $0.speechSampleRate = 22_050
                $0.speechJSONL = true
            }),
            (.speechDiarize, "speech.diarize", {
                $0.inputPath = "/tmp/meeting.wav"
                $0.outputPath = "/tmp/meeting.json"
                $0.speechDiarizationFormat = "rttm"
                $0.speechDiarizationThreshold = 0.42
                $0.speechDiarizationMinDuration = 0.3
                $0.speechDiarizationMergeGap = 0.4
                $0.quiet = true
            }),
            (.speechProfileList, "speech.profile.list", { _ in }),
            (.speechProfileCreate, "speech.profile.create", {
                $0.inputPath = "/tmp/voice.wav"
                $0.secondaryText = "Transcript"
                $0.quiet = true
            }),
            (.speechProfileDelete, "speech.profile.delete", {
                $0.prompt = "00000000-0000-0000-0000-000000000001"
            }),
            (.sfxGenerate, "sfx.generate", {
                $0.secondaryText = "speech"
                $0.sfxRenoise = "0.2,0.1"
            }),
            (.sfxVideo, "sfx.video.generate", {
                $0.inputPath = "/tmp/video.mp4"
                $0.secondaryText = "music"
                $0.sfxRenoise = "0.15"
                $0.preflight = true
                $0.json = true
            }),
            (.sfxAEEncode, "sfx.ae.encode", { $0.inputPath = "/tmp/audio.wav" }),
            (.sfxAEDecode, "sfx.ae.decode", { $0.inputPath = "/tmp/latents.npy" }),
            (.sfxClapScore, "sfx.clap.score", { $0.inputPath = "/tmp/audio.wav" }),
            (.sfxConditionText, "sfx.condition.text", { _ in }),
            (.pluginList, "plugin.list", {
                $0.pluginCatalogURL = "/tmp/catalog.json"
                $0.json = true
            }),
            (.pluginInstall, "plugin.install", {
                $0.pluginCatalogURL = "/tmp/catalog.json"
                $0.pluginChannel = "stable"
                $0.all = true
                $0.force = true
            }),
            (.pluginDoctor, "plugin.doctor", {
                $0.pluginCatalogURL = "/tmp/catalog.json"
            }),
            (.openWebui, "open-webui.quickstart", {
                $0.openWebUIPull = true
                $0.acceptModelLicense = true
                $0.openWebUISkipServer = true
                $0.openWebUISkipDocker = true
                $0.openWebUISkipConfigure = true
                $0.openWebUIReset = true
                $0.dryRun = true
                $0.quiet = true
            }),
            (.apiServe, "api.serve", {
                $0.apiLoRA = "adapter-assistant"
                $0.kvBits = 4
                $0.kvQuantScheme = "polar"
                $0.kvGroupSize = 64
                $0.quantizedKVStart = 1_024
                $0.preflight = true
                $0.json = true
            })
        ]

        for (templateID, capabilityID, mutate) in fixtures {
            let template = try XCTUnwrap(CommandCatalog.template(id: templateID))
            var draft = template.defaultDraft()
            mutate(&draft)
            XCTAssertNil(template.validationMessage(for: draft, source: .contract), "\(templateID) should validate")
            let arguments = template.arguments(from: draft, source: .contract)
            let capability = try XCTUnwrap(MereRunCapabilityCatalog.command(id: capabilityID))
            XCTAssertEqual(Array(arguments.prefix(capability.command.count)), capability.command)
            let declared = Set(capability.options.map(\.flag))
            for flag in arguments.compactMap(Self.flagName) {
                XCTAssertTrue(declared.contains(flag), "\(templateID) emitted undeclared flag \(flag)")
            }
        }
    }

    func testMusicAppArgumentsAreDeclaredBySharedCapabilityContract() throws {
        let fixtures: [(CommandTemplateID, String, (inout CommandDraft) -> Void)] = [
            (.musicGenerate, "music.generate", {
                $0.musicTask = "repaint"
                $0.musicSourceAudio = "/tmp/source.wav"
                $0.musicReferenceAudioPaths = "/tmp/voice.wav\n/tmp/timbre.wav"
                $0.musicLRCFile = "/tmp/lyrics.lrc"
                $0.musicLRCOutput = "/tmp/out.lrc"
                $0.musicAdapterPaths = "/tmp/a.safetensors\n/tmp/b.safetensors"
                $0.musicAdapterScales = "0.5\n0.75"
                $0.musicStems = "Drums,Bass,Vocals"
                $0.musicDAWBundle = "/tmp/session"
                $0.musicLMMode = "use"
                $0.musicAnalyzeSourceAudio = true
                $0.musicOverrideSteps = true
                $0.useDuration = true
                $0.musicCandidates = 3
                $0.musicKeepCandidates = true
                $0.musicRetakeSeed = "99"
                $0.musicFlowEdit = true
                $0.musicSourceCaption = "original demo"
                $0.musicSourceLyrics = "old words"
                $0.musicBPM = "122"
                $0.musicKey = "D minor"
                $0.musicTimeSignature = "4"
                $0.musicNoTiledVAE = true
                $0.musicNoRecipe = true
            }),
            (.musicAnalyze, "music.analyze", {
                $0.inputPath = "/tmp/song.wav"
                $0.useDuration = true
                $0.musicIncludeRawLM = true
                $0.musicIncludeAudioCodes = true
            }),
            (.musicTranscribe, "music.transcribe", {
                $0.inputPath = "/tmp/song.wav"
                $0.musicSampling = true
                $0.musicStrictEOS = true
                $0.musicContextOutput = "/tmp/context.json"
            }),
            (.musicSeparate, "music.separate", {
                $0.inputPath = "/tmp/song.wav"
                $0.model = "music-separate-bs-roformer-4stem"
                $0.audioOverlap = 4
                $0.audioDType = "float32"
            }),
            (.musicRealtime, "music.realtime", {
                $0.musicPlay = false
                $0.musicInteractive = true
                $0.musicMIDIInput = "OP-1"
                $0.musicMIDICCMappings = "1=temp:0.2:1.4"
            }),
            (.musicTrainAdapter, "music.train-adapter", {
                $0.inputPath = "/tmp/dataset.jsonl"
                $0.outputPath = "/tmp/music.safetensors"
                $0.musicTrainingKind = "lokr"
            }),
            (.musicServe, "music.serve", {
                $0.musicAdapterPaths = "/tmp/music.safetensors"
                $0.musicAdapterScales = "0.8"
            })
        ]

        for (templateID, capabilityID, mutate) in fixtures {
            let template = try XCTUnwrap(CommandCatalog.template(id: templateID))
            var draft = template.defaultDraft()
            mutate(&draft)
            let arguments = template.arguments(from: draft, source: .contract)
            let capability = try XCTUnwrap(MereRunCapabilityCatalog.command(id: capabilityID))
            XCTAssertEqual(Array(arguments.prefix(capability.command.count)), capability.command)
            let declared = Set(capability.options.map(\.flag))
            for flag in arguments.compactMap(Self.flagName) {
                XCTAssertTrue(declared.contains(flag), "\(templateID) emitted undeclared flag \(flag)")
            }
        }
    }

    func testMusicGenerateBuildsCompleteProductionWorkflow() throws {
        let template = try XCTUnwrap(CommandCatalog.template(id: .musicGenerate))
        var draft = template.defaultDraft()
        draft.prompt = "dream-pop vocals over live drums"
        draft.secondaryText = "[verse]\nwe rise"
        draft.musicQuality = "final"
        draft.musicTask = "repaint"
        draft.musicSourceAudio = "/tmp/demo.wav"
        draft.musicReferenceAudioPaths = "/tmp/vocal.wav\n/tmp/band.wav"
        draft.musicLMMode = "use"
        draft.musicLMTemperature = 0.7
        draft.musicLMRepetitionPenalty = 1.08
        draft.musicAnalyzeSourceAudio = true
        draft.useDuration = true
        draft.durationSeconds = 42
        draft.musicOverrideSteps = true
        draft.steps = 60
        draft.musicCandidates = 4
        draft.musicKeepCandidates = true
        draft.musicAdapterPaths = "/tmp/style.safetensors\n/tmp/singer.safetensors"
        draft.musicAdapterScales = "0.6\n0.8"
        draft.musicStems = "Drums,Bass,Vocals"
        draft.musicDAWBundle = "/tmp/session"
        // Stem export runs on the ACE-Step Base checkpoint; Turbo leaves it off.
        draft.model = "music-acestep-1.5-turbo"
        XCTAssertFalse(template.arguments(from: draft, source: .contract).contains("--stems"))
        draft.model = "music-acestep-xl-base"
        draft.musicFlowEdit = true
        draft.musicSourceCaption = "rough acoustic demo"
        draft.musicSourceLyrics = "old lyric"

        let args = template.arguments(from: draft, source: .contract)
        assertPair(args, "--quality", "final")
        assertPair(args, "--task-type", "repaint")
        assertPair(args, "--source-audio", "/tmp/demo.wav")
        XCTAssertEqual(args.filter { $0 == "--reference-audio" }.count, 2)
        XCTAssertEqual(args.filter { $0 == "--adapter" }.count, 2)
        XCTAssertEqual(args.filter { $0 == "--adapter-scale" }.count, 2)
        assertPair(args, "--duration", "42")
        assertPair(args, "--steps", "60")
        assertPair(args, "--candidates", "4")
        assertPair(args, "--stems", "Drums,Bass,Vocals")
        assertPair(args, "--daw-bundle", "/tmp/session")
        XCTAssertTrue(args.contains("--use-lm"))
        assertPair(args, "--lm-temperature", "0.7")
        assertPair(args, "--lm-repetition-penalty", "1.08")
        XCTAssertTrue(args.contains("--analyze-source-audio"))
        XCTAssertTrue(args.contains("--keep-candidates"))
        XCTAssertTrue(args.contains("--flow-edit"))
    }

    func testMusicStudioMapsProductionWorkflow() throws {
        var draft = StudioDraft()
        draft.reset(for: .music)
        draft.prompt = "cinematic art-pop single"
        draft.secondaryText = "[chorus]\nwe are alive"
        draft.musicQuality = "final"
        draft.musicTask = "cover"
        draft.musicSourceAudio = "/tmp/source.wav"
        draft.musicReferenceAudioPaths = "/tmp/timbre.wav"
        draft.musicLMMode = "use"
        draft.musicAnalyzeSourceAudio = true
        draft.useDuration = true
        draft.durationSeconds = 60
        draft.musicOverrideSteps = true
        draft.steps = 60
        draft.musicCandidates = 4
        draft.musicKeepCandidates = true
        draft.musicAdapterPaths = "/tmp/artist.safetensors"
        draft.musicAdapterScales = "0.7"
        draft.musicStems = "Drums,Bass,Vocals"
        draft.musicDAWBundle = "/tmp/daw"
        draft.model = "music-acestep-xl-base"

        let request = try StudioCommandAdapter.makeRequest(mode: .music, draft: draft, source: .contract)
        let args = request.template.arguments(from: request.draft, source: .contract)
        assertPair(args, "--quality", "final")
        assertPair(args, "--task-type", "cover")
        assertPair(args, "--source-audio", "/tmp/source.wav")
        assertPair(args, "--duration", "60")
        assertPair(args, "--steps", "60")
        assertPair(args, "--candidates", "4")
        assertPair(args, "--adapter", "/tmp/artist.safetensors")
        assertPair(args, "--adapter-scale", "0.7")
        assertPair(args, "--stems", "Drums,Bass,Vocals")
        assertPair(args, "--daw-bundle", "/tmp/daw")
        XCTAssertTrue(args.contains("--use-lm"))
        XCTAssertTrue(args.contains("--analyze-source-audio"))
        XCTAssertTrue(args.contains("--keep-candidates"))
    }

    func testMusicEditingRequiresSourceAudioInStudioAndAdvanced() throws {
        var studio = StudioDraft()
        studio.reset(for: .music)
        studio.prompt = "new arrangement"
        studio.musicTask = "repaint"
        XCTAssertThrowsError(try StudioCommandAdapter.makeRequest(mode: .music, draft: studio, source: .contract))

        let template = try XCTUnwrap(CommandCatalog.template(id: .musicGenerate))
        var advanced = template.defaultDraft()
        advanced.musicTask = "cover"
        XCTAssertNotNil(template.validationMessage(for: advanced, source: .contract))
        advanced.musicSourceAudio = "/tmp/source.wav"
        XCTAssertNil(template.validationMessage(for: advanced, source: .contract))
    }

    func testMusicServerInjectsAPIKeyOutsideProcessArguments() throws {
        let template = try XCTUnwrap(CommandCatalog.template(id: .musicServe))
        var draft = template.defaultDraft()
        draft.host = "0.0.0.0"
        draft.apiKey = "music-secret"

        let arguments = template.arguments(from: draft, source: .contract)
        XCTAssertFalse(arguments.contains("--api-key"))
        XCTAssertFalse(arguments.contains("music-secret"))
        XCTAssertEqual(
            CommandLaunchEnvironment.overrides(templateID: .musicServe, draft: draft),
            ["MERERUN_API_KEY": "music-secret"]
        )
        XCTAssertNil(template.validationMessage(for: draft, source: .contract))
    }

    func testVisionAndVFXArgumentsAreDeclaredBySharedCapabilityContract() throws {
        let fixtures: [(CommandTemplateID, String, (inout CommandDraft) -> Void)] = [
            (.visionInspect, "vision.inspect", { $0.inputPath = "/tmp/a.png" }),
            (.visionEmbed, "vision.embed", {
                $0.inputPath = "/tmp/a.png"
                $0.prompt = "a maroon pickup truck"
            }),
            (.visionCaption, "vision.caption", {
                $0.inputPath = "/tmp/a.png"
                $0.visionAdditionalInputs = "/tmp/b.png"
                $0.visionPromptFile = "/tmp/prompt.txt"
                $0.visionFocus = "printed title\ncard border"
            }),
            (.visionOCR, "vision.ocr", {
                $0.inputPath = "/tmp/a.png"
                $0.backend = "infinity"
                $0.visionInfinityTask = "custom"
                $0.visionInfinityPrompt = "Return a table."
            }),
            (.visionGround, "vision.ground", { $0.inputPath = "/tmp/a.png" }),
            (.visionSegment, "vision.segment", {
                $0.inputPath = "/tmp/a.png"
                $0.visionBoxPrompts = "1,2,30,40,person"
                $0.visionPointPrompts = "10,20,positive,face"
                $0.visionMultimask = true
            }),
            (.visionTrack, "vision.track", {
                $0.inputPath = "/tmp/a.mp4"
                $0.prompt = "the runner"
                $0.preflight = true
                $0.json = true
            }),
            (.visionTrackLive, "vision.track-live", { _ in }),
            (.visionFaceDetect, "vision.face.detect", {
                $0.inputPath = "/tmp/a.png"
                $0.visionIncludeEmbeddings = true
            }),
            (.visionFaceEmbed, "vision.face.embed", {
                $0.inputPath = "/tmp/a.png"
                $0.visionFaceIndex = "1"
            }),
            (.visionFaceCompare, "vision.face.compare", {
                $0.inputPath = "/tmp/a.png"
                $0.visionSecondInputPath = "/tmp/b.png"
            }),
            (.visionFaceBatch, "vision.face.batch", {
                $0.inputPath = "/tmp/a.png"
                $0.visionAdditionalInputs = "/tmp/b.png"
                $0.visionIncludeEmbeddings = true
            }),
            (.visionPose, "vision.pose", {
                $0.inputPath = "/tmp/a.png"
                $0.visionPoseHands = false
            }),
            (.visionFlow, "vision.flow", {
                $0.inputPath = "/tmp/a.png"
                $0.visionSecondInputPath = "/tmp/b.png"
            }),
            (.visionDepthVideo, "vision.depth-video", { $0.inputPath = "/tmp/a.mp4" }),
            (.visionGeometry, "vision.geometry", { $0.inputPath = "/tmp/a.png" }),
            (.visionGeometryMultiview, "vision.geometry-multiview", {
                $0.inputPath = "/tmp/a.png"
                $0.visionAdditionalInputs = "/tmp/b.png"
            })
        ]

        for (templateID, capabilityID, mutate) in fixtures {
            let template = try XCTUnwrap(CommandCatalog.template(id: templateID))
            var draft = template.defaultDraft()
            mutate(&draft)
            XCTAssertNil(template.validationMessage(for: draft, source: .contract), "\(templateID) should validate")
            let arguments = template.arguments(from: draft, source: .contract)
            let capability = try XCTUnwrap(MereRunCapabilityCatalog.command(id: capabilityID))
            XCTAssertEqual(Array(arguments.prefix(capability.command.count)), capability.command)
            let declared = Set(capability.options.map(\.flag))
            for flag in arguments.compactMap(Self.flagName) {
                XCTAssertTrue(declared.contains(flag), "\(templateID) emitted undeclared flag \(flag)")
            }
        }
    }

    func testVisionGeometryAndPromptBuildersPreserveOrderedInputsAndCommaCoordinates() throws {
        let segment = try XCTUnwrap(CommandCatalog.template(id: .visionSegment))
        var segmentDraft = segment.defaultDraft()
        segmentDraft.inputPath = "/tmp/a.png"
        segmentDraft.prompt = ""
        segmentDraft.visionBoxPrompts = "1,2,30,40,person"
        segmentDraft.visionPointPrompts = "10,20,positive,face"
        let segmentArgs = segment.arguments(from: segmentDraft, source: .contract)
        assertPair(segmentArgs, "--box", "1,2,30,40,person")
        assertPair(segmentArgs, "--point", "10,20,positive,face")

        let geometry = try XCTUnwrap(CommandCatalog.template(id: .visionGeometryMultiview))
        var geometryDraft = geometry.defaultDraft()
        geometryDraft.inputPath = "/tmp/front.png"
        geometryDraft.visionAdditionalInputs = "/tmp/left.png\n/tmp/right.png"
        let geometryArgs = geometry.arguments(from: geometryDraft, source: .contract)
        XCTAssertEqual(
            Array(geometryArgs.prefix(5)),
            ["vision", "geometry-multiview", "/tmp/front.png", "/tmp/left.png", "/tmp/right.png"]
        )
    }

    func testVisionOCRDefaultsToARealCLIBackend() throws {
        let template = try XCTUnwrap(CommandCatalog.template(id: .visionOCR))
        var draft = template.defaultDraft()
        draft.inputPath = "/tmp/page.png"
        XCTAssertEqual(draft.backend, "lighton")
        assertPair(template.arguments(from: draft, source: .contract), "--backend", "lighton")
    }

    func testOperationsArgumentsAreDeclaredBySharedCapabilityContract() throws {
        let fixtures: [(CommandTemplateID, String, (inout CommandDraft) -> Void)] = [
            (.adapterList, "adapter.list", { _ in }),
            (.adapterPull, "adapter.pull", {
                $0.prompt = "mere-platform-assistant"
                $0.force = true
            }),
            (.runList, "run.list", {
                $0.operationsExecutor = "relay:fleet"
                $0.operationsLimit = 25
            }),
            (.runInspect, "run.inspect", {
                $0.operationsReference = "relay://fleet/job-1"
            }),
            (.runWatch, "run.watch", {
                $0.operationsReference = "relay://fleet/job-1"
                $0.operationsJSONStream = true
            }),
            (.runFetch, "run.fetch", {
                $0.operationsReference = "relay://fleet/job-1"
                $0.operationsArtifacts = "preview\nfinal"
            }),
            (.runCancel, "run.cancel", {
                $0.operationsReference = "/tmp/runs/job-1"
            }),
            (.runRetry, "run.retry", {
                $0.operationsReference = "relay://fleet/job-1"
            }),
            (.worldServe, "world.serve", {
                $0.operationsPrepare = true
                $0.operationsStateDirectory = "/tmp/world"
            }),
            (.statusSnapshot, "status", { _ in }),
            (.qualityGate, "gate", {
                $0.operationsGateSuite = "text,vision"
                $0.operationsStrictPerformance = true
            }),
            (.modelStorage, "model.storage", { _ in }),
            (.modelGarbageCollect, "model.gc", { $0.force = true }),
            (.modelRuntimeGet, "model.runtime.get", { _ in }),
            (.modelRuntimeSet, "model.runtime.set", {
                $0.operationsRuntimeAlias = "assistant"
                $0.operationsPinned = true
                $0.operationsRuntimeTTL = "900"
                $0.operationsRuntimeContext = "32768"
                $0.operationsRuntimeMaxTokens = "2048"
                $0.operationsRuntimeTemperature = "0.4"
                $0.operationsRuntimeTopP = "0.9"
                $0.operationsRuntimeMinP = "0.02"
                $0.operationsRuntimeEngine = "text-chat-laguna"
                $0.operationsRuntimeKVCacheMode = "auto"
            })
        ]

        for (templateID, capabilityID, mutate) in fixtures {
            let template = try XCTUnwrap(CommandCatalog.template(id: templateID))
            var draft = template.defaultDraft()
            mutate(&draft)
            XCTAssertNil(template.validationMessage(for: draft, source: .contract), "\(templateID) should validate")
            let arguments = template.arguments(from: draft, source: .contract)
            let capability = try XCTUnwrap(MereRunCapabilityCatalog.command(id: capabilityID))
            XCTAssertEqual(Array(arguments.prefix(capability.command.count)), capability.command)
            let declared = Set(capability.options.map(\.flag))
            for flag in arguments.compactMap(Self.flagName) {
                XCTAssertTrue(declared.contains(flag), "\(templateID) emitted undeclared flag \(flag)")
            }
        }
    }

    func testRunFetchRejectsConflictingArtifactSelections() throws {
        let template = try XCTUnwrap(CommandCatalog.template(id: .runFetch))
        var draft = template.defaultDraft()
        draft.operationsReference = "relay://fleet/job-1"
        draft.operationsAllArtifacts = true
        draft.operationsArtifacts = "preview"

        XCTAssertNotNil(template.validationMessage(for: draft, source: .contract))
    }

    func testWorldAndStatusAPIKeysUseEnvironmentNotProcessArguments() throws {
        for id in [CommandTemplateID.worldServe, .statusSnapshot] {
            let template = try XCTUnwrap(CommandCatalog.template(id: id))
            var draft = template.defaultDraft()
            draft.host = "0.0.0.0"
            draft.apiKey = " operator-secret "

            XCTAssertFalse(template.arguments(from: draft, source: .contract).contains("operator-secret"))
            XCTAssertEqual(
                CommandLaunchEnvironment.overrides(templateID: id, draft: draft),
                ["MERERUN_API_KEY": "operator-secret"]
            )
            XCTAssertNil(template.validationMessage(for: draft, source: .contract))
        }
    }

    func testGraphFleetAndDioramaStayExternalProductBoundaries() throws {
        let graph = try XCTUnwrap(CommandCatalog.template(id: .graphStudio))
        let node = try XCTUnwrap(CommandCatalog.template(id: .nodeConsole))

        XCTAssertEqual(graph.externalURL?.absoluteString, "https://studio.mere.run/app")
        XCTAssertEqual(node.externalURL?.absoluteString, "https://relay.mere.run")
        XCTAssertTrue(graph.arguments(from: graph.defaultDraft(), source: .contract).isEmpty)
        XCTAssertTrue(node.arguments(from: node.defaultDraft(), source: .contract).isEmpty)
        XCTAssertEqual(StudioProductBoundary.dioramaURL.absoluteString, "https://diorama.mere.run")

        let worldRuntime = try XCTUnwrap(CommandCatalog.template(id: .worldServe))
        XCTAssertEqual(
            Array(worldRuntime.arguments(from: worldRuntime.defaultDraft(), source: .contract).prefix(2)),
            ["world", "serve"]
        )
    }

    func testStudioServerStatusParsesSnapshot() {
        let json = """
        {"server":{"url":"http://127.0.0.1:8080","health":"ok","loadedModels":["text-chat-gemma4"]},\
        "knownModelCount":40,\
        "installedModels":[{"id":"a","category":"text","size":"1 GB"},{"id":"b","category":"image","size":"2 GB"}]}
        """
        let status = StudioServerStatus.parse(jsonStdout: "probing...\n" + json + "\n")
        XCTAssertEqual(status?.health, "ok")
        XCTAssertEqual(status?.loadedModels, ["text-chat-gemma4"])
        XCTAssertEqual(status?.installedCount, 2)
        XCTAssertEqual(status?.isReachable, true)
    }

    func testStudioServerStatusParsesSkippedModelLocations() {
        let json = """
        {"server":{"health":"down","loadedModels":[]},"installedModels":[],\
        "modelLocationIssues":[{"path":"/Volumes/MODELS","problem":"unresponsive"},\
        {"path":"/Volumes/Home/models","problem":"denied"}]}
        """
        XCTAssertEqual(StudioServerStatus.parse(jsonStdout: json)?.skippedLocations, [
            StudioSkippedModelLocation(path: "/Volumes/MODELS", problem: .unresponsive),
            StudioSkippedModelLocation(path: "/Volumes/Home/models", problem: .denied),
        ])
        let older = #"{"server":{"health":"down","loadedModels":[]},"installedModels":[]}"#
        XCTAssertEqual(StudioServerStatus.parse(jsonStdout: older)?.skippedLocations, [])
    }

    func testStudioServerStatusReturnsNilForNonJSON() {
        XCTAssertNil(StudioServerStatus.parse(jsonStdout: "connection refused"))
    }

    func testStudioVoiceProfileParsesTabSeparatedList() {
        let out = "11111111-1111-1111-1111-111111111111\tNarrator\t2026-06-01\n"
            + "22222222-2222-2222-2222-222222222222\tHero\t2026-06-02\n"
        let profiles = StudioVoiceProfile.parse(listOutput: out)
        XCTAssertEqual(profiles.count, 2)
        XCTAssertEqual(profiles.first?.name, "Narrator")
        XCTAssertEqual(profiles.last?.id, "22222222-2222-2222-2222-222222222222")
    }

    private func assertPair(_ args: [String], _ flag: String, _ value: String,
                            file: StaticString = #filePath, line: UInt = #line) {
        guard let index = args.firstIndex(of: flag), index + 1 < args.count else {
            XCTFail("flag \(flag) not found in \(args)", file: file, line: line)
            return
        }
        XCTAssertEqual(args[index + 1], value, file: file, line: line)
    }

    func testStudioRunRequestBuildsImageCommandWithDefaultOutput() throws {
        var draft = StudioDraft()
        draft.reset(for: .createImage)
        draft.prompt = "a porcelain teapot on linen"
        draft.secondaryText = "blurry"
        draft.width = 768
        draft.height = 512
        draft.steps = 8

        let request = try StudioCommandAdapter.makeRequest(mode: .createImage, draft: draft, source: .contract)

        XCTAssertEqual(request.templateID, .imageGenerate)
        XCTAssertEqual(request.draft.model, "image-zimage-turbo-4bit")
        XCTAssertEqual(request.draft.prompt, "a porcelain teapot on linen")
        XCTAssertEqual(request.draft.secondaryText, "blurry")
        XCTAssertEqual(request.draft.width, 768)
        XCTAssertEqual(request.draft.height, 512)
        XCTAssertEqual(request.draft.steps, 8)
        XCTAssertEqual(request.expectedOutputURL?.pathExtension, "png")
    }

    func testImageTrainLoRATemplateBuildsTrainingCommand() throws {
        let template = try XCTUnwrap(CommandCatalog.template(id: .imageTrainLoRA))
        var draft = template.defaultDraft()
        draft.inputPath = "/tmp/krea-dataset"
        draft.outputPath = "/tmp/krea-style.safetensors"
        draft.width = 768
        draft.height = 768
        draft.steps = 1200
        draft.seed = "7"
        draft.trainingResumePath = "/tmp/checkpoint-step750.safetensors"

        XCTAssertEqual(template.inputKind, .directory)
        XCTAssertEqual(template.defaultModel, "image-krea2-raw")
        XCTAssertEqual(
            template.arguments(from: draft, source: .contract),
            [
                "image", "train-lora",
                "--output", "/tmp/krea-style.safetensors",
                "--data", "/tmp/krea-dataset",
                "--width", "768",
                "--height", "768",
                "--training-steps", "1200",
                "--model", "image-krea2-raw",
                "--learning-rate", "0.0001",
                "--rank", "16",
                "--batch-size", "1",
                "--max-text-length", "512",
                "--scheduler-steps", "1000",
                "--seed", "7",
            ]
        )
        // Only the Klein trainer resumes; the draft keeps the checkpoint for it.
        draft.model = "image-klein-base-9b"
        assertPair(template.arguments(from: draft, source: .contract), "--resume-from", "/tmp/checkpoint-step750.safetensors")
    }

    func testImageTrainingRecipeIsNotSilentlyOverriddenByFormDefaults() throws {
        let template = try XCTUnwrap(CommandCatalog.template(id: .imageTrainLoRA))
        var draft = template.defaultDraft()
        draft.inputPath = "/tmp/style"
        draft.trainingRecipe = "krea-fast-style"

        let recipeArgs = template.arguments(from: draft, source: .contract)
        assertPair(recipeArgs, "--recipe", "krea-fast-style")
        XCTAssertFalse(recipeArgs.contains("--model"))
        XCTAssertFalse(recipeArgs.contains("--width"))
        XCTAssertFalse(recipeArgs.contains("--height"))
        XCTAssertFalse(recipeArgs.contains("--training-steps"))
        XCTAssertFalse(recipeArgs.contains("--learning-rate"))
        XCTAssertFalse(recipeArgs.contains("--rank"))

        draft.overrideTrainingRecipe = true
        let overrideArgs = template.arguments(from: draft, source: .contract)
        XCTAssertTrue(overrideArgs.contains("--model"))
        XCTAssertTrue(overrideArgs.contains("--width"))
        XCTAssertTrue(overrideArgs.contains("--training-steps"))
        XCTAssertTrue(overrideArgs.contains("--learning-rate"))
        XCTAssertTrue(overrideArgs.contains("--rank"))
    }

    func testImageGenerateBuildsMultiReferenceStructuredPromptLoRAAndKreaControls() throws {
        let template = try XCTUnwrap(CommandCatalog.template(id: .imageGenerate))
        var draft = template.defaultDraft()
        draft.model = "image-krea2-raw"
        draft.referenceImagePaths = "/tmp/face.png\n/tmp/style.png"
        draft.keepOriginalAspect = true
        draft.strength = 0.4
        draft.structuredPrompt = true
        draft.structuredPromptModel = "text-chat-q36-nano"
        draft.structuredPromptModelRoot = "/tmp/q36"
        draft.structuredPromptMaxTokens = 1024
        draft.structuredPromptOutputPath = "/tmp/caption.json"
        draft.loraPath = "adapter-portrait"
        draft.loraScale = 0.75
        draft.sigmaShift = 8
        draft.kreaConditioningMultiplier = 1.25
        draft.kreaConditioningLayerWeights = "1,1,2.5"
        draft.kreaBaseQuantizationBits = "8"
        draft.preflight = true
        draft.json = true
        draft.progressJSON = true

        let args = template.arguments(from: draft, source: .contract)
        // Krea 2 takes no reference images, and only HiDream-O1 keeps the original aspect.
        XCTAssertFalse(args.contains("--ref-image"))
        XCTAssertFalse(args.contains("--keep-original-aspect"))
        assertPair(args, "--structured-prompt-model", "text-chat-q36-nano")
        assertPair(args, "--structured-prompt-model-root", "/tmp/q36")
        assertPair(args, "--structured-prompt-max-tokens", "1024")
        assertPair(args, "--structured-prompt-output", "/tmp/caption.json")
        assertPair(args, "--lora", "adapter-portrait")
        assertPair(args, "--lora-scale", "0.75")
        assertPair(args, "--sigma-shift", "8")
        assertPair(args, "--krea-conditioning-multiplier", "1.25")
        assertPair(args, "--krea-conditioning-layer-weights", "1,1,2.5")
        assertPair(args, "--krea-base-quantization-bits", "8")
        XCTAssertTrue(args.contains("--structured-prompt"))
        XCTAssertTrue(args.contains("--preflight"))
        XCTAssertTrue(args.contains("--json"))
        XCTAssertTrue(args.contains("--progress-json"))
    }

    func testImageStudioMapsReferenceLoRAStructuredPromptAndPreflightControls() throws {
        var draft = StudioDraft()
        draft.reset(for: .createImage)
        draft.model = "image-krea2-raw"
        draft.prompt = "editorial portrait"
        draft.referenceImagePaths = "/tmp/person.png\n/tmp/wardrobe.png"
        draft.keepOriginalAspect = true
        draft.structuredPrompt = true
        draft.structuredPromptModel = "text-chat-q36-nano"
        draft.structuredPromptMaxTokens = 1024
        draft.imageMaxSequenceLength = 768
        draft.loraPath = "adapter-editorial"
        draft.loraScale = 0.6
        draft.sigmaShift = 8
        draft.kreaConditioningMultiplier = 1.2
        draft.kreaConditioningLayerWeights = "1,1,2"
        draft.kreaBaseQuantizationBits = "4"
        draft.preflight = true
        draft.preflightJSON = true
        draft.progressJSON = true

        let request = try StudioCommandAdapter.makeRequest(mode: .createImage, draft: draft, source: .contract)
        let args = request.template.arguments(from: request.draft, source: .contract)
        // Krea 2 takes no reference images or text-encoder budget, and only HiDream-O1 keeps the
        // original aspect; the draft keeps them for the models that do.
        XCTAssertFalse(args.contains("--ref-image"))
        XCTAssertFalse(args.contains("--max-sequence-length"))
        XCTAssertFalse(args.contains("--keep-original-aspect"))
        XCTAssertEqual(draft.referenceImagePaths, "/tmp/person.png\n/tmp/wardrobe.png")
        assertPair(args, "--structured-prompt-model", "text-chat-q36-nano")
        assertPair(args, "--structured-prompt-max-tokens", "1024")
        assertPair(args, "--lora", "adapter-editorial")
        assertPair(args, "--lora-scale", "0.6")
        assertPair(args, "--sigma-shift", "8")
        assertPair(args, "--krea-conditioning-multiplier", "1.2")
        assertPair(args, "--krea-conditioning-layer-weights", "1,1,2")
        assertPair(args, "--krea-base-quantization-bits", "4")
        XCTAssertTrue(args.contains("--structured-prompt"))
        XCTAssertTrue(args.contains("--preflight"))
        XCTAssertTrue(args.contains("--json"))
        XCTAssertTrue(args.contains("--progress-json"))
    }

    func testImageStudioMapsVisualMaskAndOutpaintContract() throws {
        var draft = StudioDraft()
        draft.reset(for: .createImage)
        draft.prompt = "replace the painted sign and extend the street"
        draft.inputPath = "/tmp/source.png"
        draft.imageMaskPath = "/tmp/mask.png"
        draft.imageOutpaintTop = 64
        draft.imageOutpaintRight = 128
        draft.imageOutpaintBottom = 64
        draft.imageMaskFeather = 24

        let request = try StudioCommandAdapter.makeRequest(mode: .createImage, draft: draft, source: .contract)
        let args = request.template.arguments(from: request.draft, source: .contract)
        assertPair(args, "--mask", "/tmp/mask.png")
        assertPair(args, "--outpaint", "64,128,64,0")
        assertPair(args, "--mask-feather", "24")
    }

    func testImageAppArgumentsAreDeclaredBySharedCapabilityContract() throws {
        let fixtures: [(CommandTemplateID, String, (inout CommandDraft) -> Void)] = [
            (.imageGenerate, "image.generate", {
                $0.referenceImagePaths = "/tmp/a.png\n/tmp/b.png"
                $0.structuredPrompt = true
                $0.loraPath = "adapter-style"
                $0.preflight = true
                $0.json = true
            }),
            (.imageUpscale, "image.upscale", {
                $0.inputPath = "/tmp/photo.png"
                $0.modelRoot = "/tmp/kandinsky"
                $0.imageUpscaleScale = 2
                $0.imageUpscaleCreativity = 7
                $0.quiet = true
            }),
            (.imageTrainLoRA, "image.train-lora", {
                $0.inputPath = "/tmp/dataset"
                $0.trainingRecipe = "klein-fast-style"
                $0.sampleInterval = 100
                $0.visualize = true
                $0.preflight = true
                $0.json = true
            }),
            (.imageValidate, "image.validate", {
                $0.all = true
                $0.referenceDirectoryPath = "/tmp/reference"
            }),
            (.imageDatasetDiscover, "image.dataset.discover", {
                $0.inputPath = "/tmp/datasets"
                $0.trainingOutputRoot = "/tmp/runs"
            }),
            (.imageRunPlan, "image.run-plan", {
                $0.inputPath = "/tmp/plan.json"
                $0.preflight = true
            }),
            (.imageVisualizeRun, "image.visualize-run", {
                $0.inputPath = "/tmp/run"
            }),
            (.imageReconstruct3D, "image.reconstruct-3d", {
                $0.inputPath = "/tmp/object.png"
                $0.dryRun = true
                $0.json = true
            }),
            (.imageReconstruct3DTrellis2, "image.reconstruct-3d-trellis2", {
                $0.inputPath = "/tmp/object.png"
                $0.dryRun = true
                $0.json = true
            }),
            (.imageReconstruct3DMultiview, "image.reconstruct-3d-multiview", {
                $0.referenceImagePaths = [
                    "/tmp/front.png", "/tmp/right.png", "/tmp/back.png", "/tmp/left.png"
                ].joined(separator: "\n")
                $0.dryRun = true
                $0.json = true
            }),
            (.visionImageTo3DIdol, "vision.image-to-3d-idol", {
                $0.inputPath = "/tmp/object.png"
                $0.model = "/tmp/idol"
                $0.idolDINOPath = "/tmp/dinov3"
                $0.idolVAEPath = "/tmp/flux2-vae"
                $0.idolMode = "real"
                $0.dryRun = true
                $0.json = true
            })
        ]

        for (templateID, capabilityID, mutate) in fixtures {
            let template = try XCTUnwrap(CommandCatalog.template(id: templateID))
            var draft = template.defaultDraft()
            mutate(&draft)
            XCTAssertNil(template.validationMessage(for: draft, source: .contract), "\(templateID) should validate")
            let arguments = template.arguments(from: draft, source: .contract)
            let capability = try XCTUnwrap(MereRunCapabilityCatalog.command(id: capabilityID))
            XCTAssertEqual(Array(arguments.prefix(capability.command.count)), capability.command)
            let declared = Set(capability.options.map(\.flag))
            for flag in arguments.compactMap(Self.flagName) {
                XCTAssertTrue(declared.contains(flag), "\(templateID) emitted undeclared flag \(flag)")
            }
        }
    }

    func testReadImageVariantsResolveToDistinctTemplates() throws {
        var draft = StudioDraft()
        draft.reset(for: .readImage)
        draft.inputPath = "/tmp/image.png"
        draft.prompt = "What text is visible?"

        draft.readImageAction = .inspect
        XCTAssertEqual(try StudioCommandAdapter.makeRequest(mode: .readImage, draft: draft, source: .contract).templateID, .visionInspect)

        draft.readImageAction = .caption
        XCTAssertEqual(try StudioCommandAdapter.makeRequest(mode: .readImage, draft: draft, source: .contract).templateID, .visionCaption)
    }

    func testMissingInputValidationIsFriendly() {
        var draft = StudioDraft()
        draft.reset(for: .listen)

        XCTAssertThrowsError(try StudioCommandAdapter.makeRequest(mode: .listen, draft: draft, source: .contract)) { error in
            XCTAssertEqual(error as? StudioCommandError, .missingInput("audio"))
        }
    }

    func testListenStudioUsesParakeetForCapabilityAndPullChecks() throws {
        var draft = StudioDraft()
        draft.reset(for: .listen)

        XCTAssertEqual(
            StudioCommandAdapter.capabilityRequirement(for: .listen, draft: draft, source: .contract),
            .managedModel("speech-asr-parakeet-tdt-0.6b-v3")
        )

        let request = try XCTUnwrap(StudioCommandAdapter.pullRequest(for: .listen, draft: draft, source: .contract))
        XCTAssertEqual(request.draft.model, "speech-asr-parakeet-tdt-0.6b-v3")
    }

    func testReadImageInspectAndCaptionAreNotGated() {
        var draft = StudioDraft()
        draft.reset(for: .readImage)

        // Inspect/caption use a vision-language model the CLI auto-downloads on demand, so
        // they are not gated by the managed capability catalog (the run proceeds and the
        // CLI fetches the model itself).
        draft.readImageAction = .inspect
        XCTAssertNil(StudioCommandAdapter.capabilityRequirement(for: .readImage, draft: draft, source: .contract))

        draft.readImageAction = .caption
        XCTAssertNil(StudioCommandAdapter.capabilityRequirement(for: .readImage, draft: draft, source: .contract))
    }

    /// OCR moved to Vision ▸ Document; a saved Read draft that still names it opens on Inspect.
    func testASavedReadDraftThatChoseOCRDecodesAsInspect() throws {
        let decoded = try JSONDecoder().decode([StudioReadImageAction].self, from: Data(#"["ocr","caption"]"#.utf8))
        XCTAssertEqual(decoded, [.inspect, .caption])
        XCTAssertEqual(StudioReadImageAction.allCases.map(\.templateID), [.visionInspect, .visionCaption])
        XCTAssertEqual(CommandTemplateID.visionOCR.studioTask, .visionDocument)
    }

    func testReadImageModelOverrideGatesOnThatManagedModel() throws {
        var draft = StudioDraft()
        draft.reset(for: .readImage)
        draft.readImageAction = .inspect
        draft.model = "vision-ocr-lighton"

        // Naming an explicit managed model gates the run on that model and makes it pullable.
        XCTAssertEqual(
            StudioCommandAdapter.capabilityRequirement(for: .readImage, draft: draft, source: .contract),
            .managedModel("vision-ocr-lighton")
        )
        let request = try XCTUnwrap(StudioCommandAdapter.pullRequest(for: .readImage, draft: draft, source: .contract))
        XCTAssertEqual(request.draft.model, "vision-ocr-lighton")
    }

    func testUnknownReadinessBlocksRuns() {
        XCTAssertTrue(ModelReadinessState.unknown("Could not check models.").blocksRun)
    }

    func testStudioProgressParserParsesPercentBytesAndSpeed() {
        let bytes = StudioProgressParser.parse("[image-zimage-nano] 45%  1.2 GB / 3.4 GB")
        XCTAssertEqual(bytes?.label, "image-zimage-nano")
        XCTAssertEqual(bytes?.fractionCompleted ?? -1, 0.45, accuracy: 0.001)
        XCTAssertEqual(bytes?.detail, "1.2 GB / 3.4 GB")

        let speed = StudioProgressParser.parse("[m] 10%  (45 MB/s)")
        XCTAssertEqual(speed?.fractionCompleted ?? -1, 0.10, accuracy: 0.001)

        let fractional = StudioProgressParser.parse(
            "[image-zimage-nano] 0.4%  4 MB / 1 GB  2 MB/s  ETA 8m 18s"
        )
        XCTAssertEqual(fractional?.fractionCompleted ?? -1, 0.004, accuracy: 0.0001)
        XCTAssertEqual(fractional?.detail, "4 MB / 1 GB 2 MB/s ETA 8m 18s")

        let generation = StudioProgressParser.parse(
            #"{"event":"progress","stage":"denoising","step":2,"total_steps":4}"#
        )
        XCTAssertEqual(generation?.label, "Denoising")
        XCTAssertEqual(generation?.fractionCompleted ?? -1, 0.75, accuracy: 0.001)
        XCTAssertEqual(generation?.detail, "Step 3 of 4")

        let training = StudioProgressParser.parse("Training (42/100) loss 0.123456")
        XCTAssertEqual(training?.label, "Training")
        XCTAssertEqual(training?.fractionCompleted ?? -1, 0.42, accuracy: 0.001)
        XCTAssertEqual(training?.detail, "Step 42 of 100 · loss 0.123456")

        let musicTraining = StudioProgressParser.parse("ACE-Step adapter step 30/100 loss=0.543210")
        XCTAssertEqual(musicTraining?.label, "Training")
        XCTAssertEqual(musicTraining?.fractionCompleted ?? -1, 0.30, accuracy: 0.001)

        let scail = StudioProgressParser.parse("Denoising 3/4")
        XCTAssertEqual(scail?.label, "Denoising")
        XCTAssertEqual(scail?.fractionCompleted ?? -1, 0.75, accuracy: 0.001)

        let realtime = StudioProgressParser.parse("Realtime frame 125/500")
        XCTAssertEqual(realtime?.label, "Realtime music")
        XCTAssertEqual(realtime?.fractionCompleted ?? -1, 0.25, accuracy: 0.001)

        let trellis = StudioProgressParser.parse("Sampling PBR texture latent 8/16")
        XCTAssertEqual(trellis?.label, "PBR texture")
        XCTAssertEqual(trellis?.fractionCompleted ?? -1, 0.5, accuracy: 0.001)

        let temporalDepth = StudioProgressParser.parse("[depth-video] Running temporal window 3 of 9")
        XCTAssertEqual(temporalDepth?.label, "Temporal depth")
        XCTAssertEqual(temporalDepth?.fractionCompleted ?? -1, 1.0 / 3.0, accuracy: 0.001)

        let geometryStage = StudioProgressParser.parse("[geometry] Exporting point cloud")
        XCTAssertEqual(geometryStage?.label, "Geometry")
        XCTAssertNil(geometryStage?.fractionCompleted)
        XCTAssertEqual(geometryStage?.detail, "Exporting point cloud")

        let scailStage = StudioProgressParser.parse("encodingReferenceImages")
        XCTAssertEqual(scailStage?.label, "Encoding references")
        XCTAssertNil(scailStage?.fractionCompleted)

        // Non-progress lines are not misclassified.
        XCTAssertNil(StudioProgressParser.parse("just a normal log line"))
        XCTAssertNil(StudioProgressParser.parse("[info] starting up"))
    }

    func testStudioResultParserExtractsBarePathFromStdout() {
        // Media commands print only the artifact path on stdout (diagnostics go to stderr).
        let stdout = "/Users/me/Documents/render.png\n"
        XCTAssertEqual(StudioResultParser.outputPaths(fromStdout: stdout), ["/Users/me/Documents/render.png"])
    }

    func testMusicArtifactDiscoveryIncludesCandidatesStemsSidecarsAndDAWFiles() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("studio-music-artifacts-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let daw = root.appendingPathComponent("daw", isDirectory: true)
        try FileManager.default.createDirectory(at: daw, withIntermediateDirectories: true)
        let primary = root.appendingPathComponent("song.wav")
        let expectedFiles = [
            primary,
            root.appendingPathComponent("song.candidate-2.seed-44.wav"),
            root.appendingPathComponent("song.stem-vocals.wav"),
            root.appendingPathComponent("song.recipe.json"),
            root.appendingPathComponent("song.lrc"),
            daw.appendingPathComponent("song.rpp"),
        ]
        for url in expectedFiles {
            try Data("x".utf8).write(to: url)
        }
        var draft = CommandDraft()
        draft.musicDAWBundle = daw.path

        let artifacts = StudioArtifactDiscovery.urls(
            templateID: .musicGenerate,
            draft: draft,
            primaryOutput: primary
        )

        let expected = expectedFiles + [daw]
        XCTAssertEqual(Set(artifacts.map(\.standardizedFileURL)), Set(expected.map(\.standardizedFileURL)))
        XCTAssertEqual(artifacts.first, primary)
    }

    func testTrainingArtifactDiscoveryIncludesLossAndPreviewSamples() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("studio-training-artifacts-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let samples = root.appendingPathComponent("samples", isDirectory: true)
        try FileManager.default.createDirectory(at: samples, withIntermediateDirectories: true)
        let output = root.appendingPathComponent("portrait.safetensors")
        let loss = root.appendingPathComponent("portrait.loss.csv")
        let sample = samples.appendingPathComponent("portrait-step50-sample.png")
        for url in [output, loss, sample] {
            try Data("x".utf8).write(to: url)
        }

        let artifacts = StudioArtifactDiscovery.urls(
            templateID: .imageTrainLoRA,
            draft: CommandDraft(),
            primaryOutput: output
        )

        let paths = Set(artifacts.map { $0.standardizedFileURL.path })
        XCTAssertTrue(paths.contains(loss.standardizedFileURL.path), "\(artifacts)")
        XCTAssertTrue(paths.contains(sample.standardizedFileURL.path), "\(artifacts)")
    }

    func testStudioResultParserReturnsMostRecentPathFirst() {
        let stdout = "/tmp/first.wav\n/tmp/second.wav\n"
        XCTAssertEqual(
            StudioResultParser.outputPaths(fromStdout: stdout),
            ["/tmp/second.wav", "/tmp/first.wav"]
        )
    }

    func testStudioResultParserExtractsRightSideOfArrowPair() {
        // vision ocr/caption print `input -> output`; the artifact is the right-hand side.
        let stdout = "/in/page.png -> /out/page.txt\n"
        XCTAssertEqual(StudioResultParser.outputPaths(fromStdout: stdout), ["/out/page.txt"])
        let unicodeArrow = "/in/page.png → /out/page.md\n"
        XCTAssertEqual(StudioResultParser.outputPaths(fromStdout: unicodeArrow), ["/out/page.md"])
    }

    func testStudioResultParserIgnoresNonPathLines() {
        // Transcription emits prose on stdout, not a path — nothing should be parsed.
        let stdout = "This is the transcript of the audio file.\nSecond sentence here.\n"
        XCTAssertTrue(StudioResultParser.outputPaths(fromStdout: stdout).isEmpty)
    }

    func testChatConversationRequestStreamsAndCarriesConversationID() throws {
        var draft = StudioDraft()
        draft.reset(for: .chat)
        draft.prompt = "User: hi\n\nAssistant: hey\n\nUser: more"
        draft.secondaryText = "Be terse."
        let conversationID = UUID()
        let request = try StudioCommandAdapter.makeRequest(
            mode: .chat, draft: draft, conversationID: conversationID, source: .contract
        )
        XCTAssertEqual(request.conversationID, conversationID)
        XCTAssertTrue(request.draft.stream)
        XCTAssertEqual(request.draft.prompt, "User: hi\n\nAssistant: hey\n\nUser: more")
        XCTAssertEqual(request.draft.secondaryText, "Be terse.")
    }

    func testChatSingleShotRequestHasNoConversationID() throws {
        var draft = StudioDraft()
        draft.reset(for: .chat)
        draft.prompt = "hello"
        let request = try StudioCommandAdapter.makeRequest(mode: .chat, draft: draft, source: .contract)
        XCTAssertNil(request.conversationID)
    }

    func testChatConversationRequestAttachesImage() throws {
        var draft = StudioDraft()
        draft.reset(for: .chat)
        draft.prompt = "what is this?"
        draft.model = "vision-chat-gemma4-12b"
        draft.inputPath = "/tmp/pic.png"
        let request = try StudioCommandAdapter.makeRequest(mode: .chat, draft: draft, conversationID: UUID(), source: .contract)
        XCTAssertEqual(request.draft.imagePath, "/tmp/pic.png")
        assertPair(request.template.arguments(from: request.draft, source: .contract), "--image", "/tmp/pic.png")
    }

    func testChatBuildsOmniAudioAndVideoFlags() throws {
        let template = try XCTUnwrap(CommandCatalog.template(id: .textChat))
        var draft = template.defaultDraft()
        draft.model = "omni-chat-nemotron3-nano-30b-a3b-bf16"
        draft.imagePath = "/tmp/in.png"
        draft.chatAudioPath = "/tmp/clip.wav"
        draft.chatVideoPath = "/tmp/clip.mp4"
        draft.stream = true
        let args = template.arguments(from: draft, source: .contract)
        assertPair(args, "--image", "/tmp/in.png")
        assertPair(args, "--audio", "/tmp/clip.wav")
        assertPair(args, "--video", "/tmp/clip.mp4")
        XCTAssertTrue(args.contains("--stream"), "an omni turn still streams")

        // Each kind on its own.
        var audioOnly = template.defaultDraft()
        audioOnly.model = "omni-chat-nemotron3-nano-30b-a3b-bf16"
        audioOnly.chatAudioPath = "/tmp/clip.wav"
        let audioArgs = template.arguments(from: audioOnly, source: .contract)
        assertPair(audioArgs, "--audio", "/tmp/clip.wav")
        XCTAssertFalse(audioArgs.contains("--video"))
        XCTAssertFalse(audioArgs.contains("--image"))
        var videoOnly = template.defaultDraft()
        videoOnly.model = "omni-chat-nemotron3-nano-30b-a3b-bf16"
        videoOnly.chatVideoPath = "/tmp/clip.mov"
        let videoArgs = template.arguments(from: videoOnly, source: .contract)
        assertPair(videoArgs, "--video", "/tmp/clip.mov")
        XCTAssertFalse(videoArgs.contains("--audio"))

        // Blank paths and models whose family reads neither leave both flags out.
        var blank = videoOnly
        blank.chatVideoPath = ""
        XCTAssertFalse(template.arguments(from: blank, source: .contract).contains("--video"))
        for model in ["text-chat-gemma4-12b-4bit", "vision-chat-gemma4-12b"] {
            var other = draft
            other.model = model
            let otherArgs = template.arguments(from: other, source: .contract)
            XCTAssertFalse(otherArgs.contains("--audio"), model)
            XCTAssertFalse(otherArgs.contains("--video"), model)
        }
    }

    func testChatRequestCarriesTheTurnsAudioAndVideoToAnOmniModel() throws {
        var draft = StudioDraft()
        draft.reset(for: .chat)
        draft.prompt = "What happens in this clip?"
        draft.model = "omni-chat-nemotron3-nano-30b-a3b-bf16"
        draft.chatAudioPath = "/tmp/clip.wav"
        draft.chatVideoPath = "/tmp/clip.mp4"
        let request = try StudioCommandAdapter.makeRequest(mode: .chat, draft: draft, conversationID: UUID(), source: .contract)
        XCTAssertEqual(request.draft.chatAudioPath, "/tmp/clip.wav")
        XCTAssertEqual(request.draft.chatVideoPath, "/tmp/clip.mp4")
        XCTAssertTrue(request.draft.imagePath.isEmpty)
        let args = request.template.arguments(from: request.draft, source: .contract)
        assertPair(args, "--audio", "/tmp/clip.wav")
        assertPair(args, "--video", "/tmp/clip.mp4")

        var code = StudioDraft()
        code.reset(for: .code)
        code.prompt = "hi"
        code.chatAudioPath = "/tmp/clip.wav"
        let codeRequest = try StudioCommandAdapter.makeRequest(mode: .code, draft: code, source: .contract)
        XCTAssertNil(codeRequest.draft.chatAudioPath)
        XCTAssertNil(codeRequest.draft.chatVideoPath)
    }

    func testChatRefusesAnAttachmentTheModelCannotRead() throws {
        var draft = StudioDraft()
        draft.reset(for: .chat)
        draft.prompt = "Describe it"
        draft.model = "vision-chat-gemma4-12b"
        draft.chatAudioPath = "/tmp/clip.wav"
        XCTAssertThrowsError(try StudioCommandAdapter.makeRequest(mode: .chat, draft: draft, source: .contract)) { error in
            XCTAssertEqual(
                error.localizedDescription,
                "Gemma 4 12B vision can't read audio. Choose an omni model or remove the attachment."
            )
        }
        draft.chatAudioPath = nil
        draft.chatVideoPath = "/tmp/clip.mp4"
        XCTAssertThrowsError(try StudioCommandAdapter.makeRequest(mode: .chat, draft: draft, source: .contract)) { error in
            XCTAssertEqual(
                error.localizedDescription,
                "Gemma 4 12B vision can't read video. Choose an omni model or remove the attachment."
            )
        }

        var text = StudioDraft()
        text.reset(for: .chat)
        text.prompt = "Describe it"
        text.model = "text-chat-gemma4-12b-4bit"
        text.inputPath = "/tmp/pic.png"
        XCTAssertThrowsError(try StudioCommandAdapter.makeRequest(mode: .chat, draft: text, source: .contract)) { error in
            XCTAssertEqual(
                error.localizedDescription,
                "Gemma 4 can't read images. Choose a vision model or remove the attachment."
            )
        }
        // A preview (the Command view) still builds, without the file.
        let preview = try StudioCommandAdapter.makeRequest(mode: .chat, draft: text, validating: false, source: .contract)
        XCTAssertFalse(preview.template.arguments(from: preview.draft, source: .contract).contains("--image"))

        // The omni model reads all three.
        draft.model = "omni-chat-nemotron3-nano-30b-a3b-bf16"
        draft.inputPath = "/tmp/pic.png"
        draft.chatAudioPath = "/tmp/clip.wav"
        XCTAssertNoThrow(try StudioCommandAdapter.makeRequest(mode: .chat, draft: draft, source: .contract))
    }

    func testCodeConversationRequestIgnoresImage() throws {
        var draft = StudioDraft()
        draft.reset(for: .code)
        draft.prompt = "hi"
        draft.inputPath = "/tmp/pic.png"
        let request = try StudioCommandAdapter.makeRequest(mode: .code, draft: draft, conversationID: UUID(), source: .contract)
        XCTAssertTrue(request.draft.imagePath.isEmpty)
    }

    func testSpeakCloneRequestMapsProfileAndReferenceAudio() throws {
        var draft = StudioDraft()
        draft.reset(for: .speak)
        draft.prompt = "hello world"
        draft.voiceMode = "clone"
        draft.voiceProfile = "narrator-id"
        draft.refAudioPath = "/tmp/ref.wav"
        draft.saveProfileName = "Narrator"
        let request = try StudioCommandAdapter.makeRequest(mode: .speak, draft: draft, source: .contract)
        let args = request.template.arguments(from: request.draft, source: .contract)
        assertPair(args, "--mode", "clone")
        assertPair(args, "--profile", "narrator-id")
        assertPair(args, "--ref-audio", "/tmp/ref.wav")
        assertPair(args, "--save-profile", "Narrator")
    }

    func testSpeakStyleRequestOmitsCloneFlags() throws {
        var draft = StudioDraft()
        draft.reset(for: .speak)
        draft.prompt = "hello world"
        let request = try StudioCommandAdapter.makeRequest(mode: .speak, draft: draft, source: .contract)
        let args = request.template.arguments(from: request.draft, source: .contract)
        XCTAssertFalse(args.contains("--profile"))
        XCTAssertFalse(args.contains("--ref-audio"))
    }

    func testSpeakCloneWithoutSourceFailsValidation() {
        var draft = StudioDraft()
        draft.reset(for: .speak)
        draft.prompt = "hello world"
        draft.voiceMode = "clone"
        XCTAssertThrowsError(try StudioCommandAdapter.makeRequest(mode: .speak, draft: draft, source: .contract))
    }

    func testSpeakCloneWithProfilePassesValidation() throws {
        var draft = StudioDraft()
        draft.reset(for: .speak)
        draft.prompt = "hello world"
        draft.voiceMode = "clone"
        draft.voiceProfile = "narrator-id"
        XCTAssertNoThrow(try StudioCommandAdapter.makeRequest(mode: .speak, draft: draft, source: .contract))
    }

    func testChatSchemaExposesTemperatureAndMaxTokens() throws {
        var draft = StudioDraft()
        draft.reset(for: .chat)
        draft.prompt = "hi"
        draft.temperature = 0.3
        draft.minP = 0.02
        draft.maxTokens = 1234
        let request = try StudioCommandAdapter.makeRequest(mode: .chat, draft: draft, source: .contract)
        let args = request.template.arguments(from: request.draft, source: .contract)
        assertPair(args, "--temperature", "0.3")
        assertPair(args, "--min-p", "0.02")
        assertPair(args, "--max-tokens", "1234")
    }

    func testChatStudioMapsJSONLoRAKVAndPermissionControls() throws {
        var draft = StudioDraft()
        draft.reset(for: .chat)
        draft.prompt = "Return one JSON object."
        draft.responseFormat = .jsonObject
        draft.thinkingMode = .hide
        draft.contextSize = 32_768
        draft.topK = 20
        draft.minP = 0.02
        draft.kvBits = 8
        draft.kvQuantScheme = "turboquant"
        draft.kvGroupSize = 64
        draft.quantizedKVStart = 512
        draft.loraPath = "adapter-assistant"
        draft.loraScale = 0.5
        draft.tools = "write_file,shell_exec"
        draft.toolLoop = true
        draft.allowShellExec = true
        draft.allowAbsoluteToolPaths = true
        draft.autoApproveTools = true
        draft.sandboxDir = "/tmp/tools"
        draft.stats = true
        draft.preflight = true
        draft.preflightJSON = true
        draft.requireInstalled = true

        let request = try StudioCommandAdapter.makeRequest(mode: .chat, draft: draft, source: .contract)
        let args = request.template.arguments(from: request.draft, source: .contract)

        assertPair(args, "--response-format", "json_object")
        assertPair(args, "--context-size", "32768")
        XCTAssertFalse(args.contains("--top-k"), "Gemma 4 samples without top-k, so Studio leaves it off")
        assertPair(args, "--min-p", "0.02")
        assertPair(args, "--kv-bits", "8")
        assertPair(args, "--kv-quant-scheme", "turboquant")
        assertPair(args, "--lora", "adapter-assistant")
        assertPair(args, "--lora-scale", "0.5")
        assertPair(args, "--sandbox-dir", "/tmp/tools")
        XCTAssertTrue(args.contains("--no-thinking"))
        XCTAssertTrue(args.contains("--tool-loop"))
        XCTAssertTrue(args.contains("--allow-shell-exec"))
        XCTAssertTrue(args.contains("--allow-absolute-tool-paths"))
        XCTAssertTrue(args.contains("--auto-approve-tools"))
        XCTAssertTrue(args.contains("--stats"))
        XCTAssertTrue(args.contains("--preflight"))
        XCTAssertTrue(args.contains("--json"))
        XCTAssertTrue(args.contains("--require-installed"))
    }

    func testImageSchemaExposesCfgAndStrength() throws {
        var draft = StudioDraft()
        draft.reset(for: .createImage)
        draft.prompt = "a cat"
        draft.inputPath = "/tmp/base.png"
        draft.cfgScale = 6.5
        draft.strength = 0.4
        let request = try StudioCommandAdapter.makeRequest(mode: .createImage, draft: draft, source: .contract)
        let args = request.template.arguments(from: request.draft, source: .contract)
        assertPair(args, "--cfg", "6.5")
        assertPair(args, "--strength", "0.4")
    }

    func testListenSchemaExposesLanguageBackendTimestamps() throws {
        var draft = StudioDraft()
        draft.reset(for: .listen)
        draft.inputPath = "/tmp/a.wav"
        draft.language = "es"
        draft.backend = "mlx"
        draft.timestamps = false
        let request = try StudioCommandAdapter.makeRequest(mode: .listen, draft: draft, source: .contract)
        let args = request.template.arguments(from: request.draft, source: .contract)
        assertPair(args, "--language", "es")
        assertPair(args, "--backend", "mlx")
        XCTAssertTrue(args.contains("--no-timestamps"))
    }

    func testVideoSchemaUsesTypedProductSelectionAndNeverLegacyVariant() throws {
        var draft = StudioDraft()
        draft.reset(for: .video)
        draft.prompt = "a wave"
        draft.videoQuality = .final
        draft.videoOutputMode = .videoOnly
        draft.fps = 30
        draft.numFrames = 120
        let request = try StudioCommandAdapter.makeRequest(mode: .video, draft: draft, source: .contract)
        let args = request.template.arguments(from: request.draft, source: .contract)
        assertPair(args, "--quality", "final")
        assertPair(args, "--output-mode", "video-only")
        assertPair(args, "--fps", "30")
        assertPair(args, "--num-frames", "120")
        XCTAssertFalse(args.contains("--variant"))
    }

    func testVideoStudioBuildsNativeAudioAndEndKeyframeConditioning() throws {
        var draft = StudioDraft()
        draft.reset(for: .video)
        draft.prompt = "a kinetic live performance"
        draft.inputPath = "/tmp/start.png"
        draft.endImagePath = "/tmp/end.png"
        draft.endImageStrength = 0.8
        draft.audioPath = "/tmp/song.wav"
        draft.audioStartTime = 30
        draft.useDuration = true
        draft.durationSeconds = 5

        let request = try StudioCommandAdapter.makeRequest(mode: .video, draft: draft, source: .contract)
        let args = request.template.arguments(from: request.draft, source: .contract)

        assertPair(args, "--quality", "final")
        assertPair(args, "--output-mode", "audio-video")
        assertPair(args, "--audio", "/tmp/song.wav")
        assertPair(args, "--audio-start-time", "30")
        assertPair(args, "--image", "/tmp/start.png")
        assertPair(args, "--end-image", "/tmp/end.png")
        assertPair(args, "--end-image-strength", "0.8")
        assertPair(args, "--duration", "5")
        XCTAssertFalse(args.contains("--num-frames"))
    }

    func testVideoWanRequestOmitsLTXProductSelectors() throws {
        var draft = StudioDraft()
        draft.reset(for: .video)
        draft.prompt = "the camera walks forward"
        draft.model = "video-wan22-ti2v-5b-mlx"
        draft.inputPath = "/tmp/frame.png"
        let bindings = StudioContractBindings.bindings(for: .video)
        bindings["--steps"]?.write(&draft, .integer(40))
        bindings["--guidance-scale"]?.write(&draft, .number(5))
        bindings["--shift"]?.write(&draft, .number(5))

        let request = try StudioCommandAdapter.makeRequest(mode: .video, draft: draft, source: .contract)
        let args = request.template.arguments(from: request.draft, source: .contract)

        XCTAssertFalse(args.contains("--quality"))
        XCTAssertFalse(args.contains("--output-mode"))
        assertPair(args, "--steps", "40")
        assertPair(args, "--guidance-scale", "5")
        assertPair(args, "--shift", "5")
    }

    func testMiniMaxH3FL2VAUsesNativeSynchronizedContract() throws {
        var draft = StudioDraft()
        draft.reset(for: .video)
        draft.prompt = "a brass robot walking through fog"
        draft.model = "video-minimax-h3-fl2va-mlx"
        draft.numFrames = 73
        draft.steps = 40
        draft.h3Steps = 16
        draft.h3WeightMode = "quantized"
        draft.h3AccelerationMode = "maximum"
        draft.audioPath = "/tmp/should-not-be-used.wav"
        draft.timings = true

        let request = try StudioCommandAdapter.makeRequest(mode: .video, draft: draft, source: .contract)
        let args = request.template.arguments(from: request.draft, source: .contract)

        XCTAssertFalse(args.contains("--quality"))
        XCTAssertFalse(args.contains("--output-mode"))
        XCTAssertFalse(args.contains("--audio"))
        assertPair(args, "--fps", "24")
        XCTAssertFalse(args.contains("--timings"))
        assertPair(args, "--num-frames", "73")
        assertPair(args, "--steps", "16")
        assertPair(args, "--h3-weight-mode", "quantized")
        assertPair(args, "--h3-acceleration", "maximum")
    }

    func testMiniMaxH3Ref2VAPreservesOrderedMultimodalReferences() throws {
        var draft = StudioDraft()
        draft.reset(for: .video)
        draft.prompt = "use this subject, movement, and voice"
        draft.model = "video-minimax-h3-ref2va-mlx"
        draft.numFrames = 56
        draft.h3ReferenceInputs = [
            "image:/tmp/subject.png",
            "video:/tmp/motion.mp4",
            "audio:/tmp/voice.wav",
        ]

        let request = try StudioCommandAdapter.makeRequest(mode: .video, draft: draft, source: .contract)
        let args = request.template.arguments(from: request.draft, source: .contract)
        let values = args.enumerated().compactMap { index, value in
            value == "--reference" && index + 1 < args.count ? args[index + 1] : nil
        }
        XCTAssertEqual(values, draft.h3ReferenceInputs)
        XCTAssertFalse(args.contains("--image"))
        XCTAssertFalse(args.contains("--end-image"))
        XCTAssertFalse(args.contains("--quality"))
    }

    func testAudioEnhancementSeparationAndModelOptimizationAreTyped() throws {
        let enhance = try XCTUnwrap(CommandCatalog.template(id: .audioEnhance))
        var enhanceDraft = enhance.defaultDraft()
        enhanceDraft.inputPath = "/tmp/limited.wav"
        enhanceDraft.model = "audio-enhance-universr-audio"
        enhanceDraft.audioInputRate = 12_000
        enhanceDraft.audioODEMethod = "rk4"
        enhanceDraft.audioODESteps = 8
        enhanceDraft.audioGuidanceScale = 1.75
        enhanceDraft.audioChunkSeconds = 12
        let enhanceArgs = enhance.arguments(from: enhanceDraft, source: .contract)
        XCTAssertEqual(Array(enhanceArgs.prefix(3)), ["audio", "enhance", "/tmp/limited.wav"])
        assertPair(enhanceArgs, "--input-rate", "12000")
        assertPair(enhanceArgs, "--ode-method", "rk4")
        assertPair(enhanceArgs, "--ode-steps", "8")
        assertPair(enhanceArgs, "--guidance-scale", "1.75")
        let enhanceFlags = Set(try XCTUnwrap(
            MereRunCapabilityCatalog.command(id: "audio.enhance")
        ).options.map(\.flag))
        XCTAssertTrue(enhanceArgs.compactMap(Self.flagName).allSatisfy(enhanceFlags.contains))

        let separate = try XCTUnwrap(CommandCatalog.template(id: .musicSeparate))
        var separateDraft = separate.defaultDraft()
        separateDraft.inputPath = "/tmp/song.wav"
        separateDraft.model = "music-separate-bs-roformer-4stem"
        separateDraft.audioOverlap = 4
        let separateArgs = separate.arguments(from: separateDraft, source: .contract)
        XCTAssertEqual(Array(separateArgs.prefix(3)), ["music", "separate", "/tmp/song.wav"])
        assertPair(separateArgs, "--overlap", "4")
        let separateFlags = Set(try XCTUnwrap(
            MereRunCapabilityCatalog.command(id: "music.separate")
        ).options.map(\.flag))
        XCTAssertTrue(separateArgs.compactMap(Self.flagName).allSatisfy(separateFlags.contains))

        XCTAssertTrue(StudioModelOptimizationCommand.supports(modelID: "video-minimax-h3-fl2va-mlx"))
        XCTAssertEqual(
            StudioModelOptimizationCommand.arguments(
                modelID: "video-minimax-h3-fl2va-mlx",
                replacing: true
            ),
            ["model", "optimize", "video-minimax-h3-fl2va-mlx", "--json", "--force"]
        )
    }

    func testSortformerDiarizationOwnsNativeSpeakerControls() throws {
        let template = try XCTUnwrap(CommandCatalog.template(id: .speechDiarize))
        var draft = template.defaultDraft()
        draft.inputPath = "/tmp/meeting.wav"
        draft.outputPath = "/tmp/meeting.rttm"
        draft.speechDiarizationFormat = "rttm"
        draft.speechDiarizationThreshold = 0.42
        draft.speechDiarizationMinDuration = 0.3
        draft.speechDiarizationMergeGap = 0.4

        XCTAssertNil(template.validationMessage(for: draft, source: .contract))
        let arguments = template.arguments(from: draft, source: .contract)
        assertPair(arguments, "--format", "rttm")
        assertPair(arguments, "--threshold", "0.42")
        assertPair(arguments, "--min-duration", "0.3")
        assertPair(arguments, "--merge-gap", "0.4")

        draft.speechDiarizationThreshold = 1.01
        XCTAssertEqual(
            template.validationMessage(for: draft, source: .contract),
            "Diarization threshold must be between zero and one."
        )
    }

    func testVideoAppArgumentsAreDeclaredBySharedCapabilityContract() throws {
        var draft = StudioDraft()
        draft.reset(for: .video)
        draft.prompt = "a performance"
        draft.inputPath = "/tmp/start.png"
        draft.endImagePath = "/tmp/end.png"
        draft.audioPath = "/tmp/song.wav"
        draft.preflight = true
        draft.timings = true
        draft.timingsOutputPath = "/tmp/timings.json"

        let request = try StudioCommandAdapter.makeRequest(mode: .video, draft: draft, source: .contract)
        let args = request.template.arguments(from: request.draft, source: .contract)
        let declared = Set(MereRunCapabilityCatalog.videoGenerate.options.map(\.flag))

        for flag in args where flag.hasPrefix("--") {
            XCTAssertTrue(declared.contains(flag), "App emitted undeclared Video flag \(flag)")
        }
    }

    func testGuidedAdvancedVideoWorkflowsBuildContractDeclaredCommands() throws {
        let fixtures: [(CommandTemplateID, String, (inout CommandDraft) -> Void)] = [
            (.videoAnimate, "video.animate", {
                $0.prompt = "a dancer"
                $0.inputPath = "/tmp/reference.png"
                $0.referenceMaskPath = "/tmp/reference-mask.png"
                $0.drivingVideoPath = "/tmp/driving.mp4"
                $0.drivingMaskPath = "/tmp/driving-mask.mp4"
            }),
            (.videoCosmos3, "video.cosmos3", {
                $0.prompt = "a rover"
                $0.cosmosMode = "image-to-video"
                $0.cosmosImagePath = "/tmp/rover.png"
            }),
            (.videoPrepareMasks, "video.prepare-masks", {
                $0.inputPath = "/tmp/plan.json"
            }),
            (.videoExportLatents, "video.export-latents", {
                $0.prompt = "a landscape"
            }),
            (.videoSession, "video.session", { _ in })
        ]

        for (templateID, capabilityID, mutate) in fixtures {
            let template = try XCTUnwrap(CommandCatalog.template(id: templateID))
            var draft = template.defaultDraft()
            mutate(&draft)
            XCTAssertNil(template.validationMessage(for: draft, source: .contract), "\(templateID) should validate")
            let arguments = template.arguments(from: draft, source: .contract)
            let capability = try XCTUnwrap(MereRunCapabilityCatalog.command(id: capabilityID))
            XCTAssertEqual(Array(arguments.prefix(capability.command.count)), capability.command)
            let declared = Set(capability.options.map(\.flag))
            for flag in arguments.compactMap(Self.flagName) {
                XCTAssertTrue(
                    declared.contains(flag),
                    "\(templateID) emitted undeclared flag \(flag)"
                )
            }
        }
    }

    func testSCAILArgumentsPreserveEveryConditioningPairAndAdapter() throws {
        let template = try XCTUnwrap(CommandCatalog.template(id: .videoAnimate))
        var draft = template.defaultDraft()
        draft.prompt = "a dancer"
        draft.inputPath = "/tmp/reference.png"
        draft.referenceMaskPath = "/tmp/reference-mask.png"
        draft.drivingVideoPath = "/tmp/driving.mp4"
        draft.drivingMaskPath = "/tmp/driving-mask.mp4"
        draft.referenceImagePaths = "/tmp/second.png\n/tmp/third.png"
        draft.scailAdditionalReferenceMaskPaths = "/tmp/second-mask.png\n/tmp/third-mask.png"
        draft.loraPath = "/tmp/scail-lightx2v.safetensors"
        draft.loraScale = 0.8

        XCTAssertNil(template.validationMessage(for: draft, source: .contract))
        let arguments = template.arguments(from: draft, source: .contract)
        XCTAssertEqual(arguments.filter { $0 == "--additional-reference" }.count, 2)
        XCTAssertEqual(arguments.filter { $0 == "--additional-reference-mask" }.count, 2)
        assertPair(arguments, "--distilled-adapter", "/tmp/scail-lightx2v.safetensors")
        assertPair(arguments, "--distilled-adapter-strength", "0.8")

        draft.scailAdditionalReferenceMaskPaths = "/tmp/second-mask.png"
        XCTAssertEqual(
            template.validationMessage(for: draft, source: .contract),
            "Each additional SCAIL reference needs one matching reference mask."
        )
    }

    func testTrellis2ArgumentsExposeTextureAndRemeshControls() throws {
        let template = try XCTUnwrap(CommandCatalog.template(id: .imageReconstruct3DTrellis2))
        var draft = template.defaultDraft()
        draft.inputPath = "/tmp/object.png"
        draft.trellisTextureSeed = "99"
        draft.trellisNoRemesh = false
        draft.trellisRemeshBand = 1.5
        draft.trellisSealRadius = 16

        let arguments = template.arguments(from: draft, source: .contract)
        assertPair(arguments, "--texture-seed", "99")
        assertPair(arguments, "--remesh-band", "1.5")
        assertPair(arguments, "--seal-radius", "16")
        XCTAssertFalse(arguments.contains("--no-remesh"))

        let capability = try XCTUnwrap(
            MereRunCapabilityCatalog.command(id: "image.reconstruct-3d-trellis2")
        )
        let declared = Set(capability.options.map(\.flag))
        XCTAssertTrue(["--texture-seed", "--no-remesh", "--remesh-band", "--seal-radius"].allSatisfy(declared.contains))
    }

    func testVisionArtifactDiscoveryKeepsExplicitOverlayAndBatchSidecars() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("studio-vision-artifacts-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let overlay = root.appendingPathComponent("result.json")
        let batch = root.appendingPathComponent("faces.jsonl")
        try Data("{}".utf8).write(to: overlay)
        try Data("{}\n".utf8).write(to: batch)

        var faceDraft = CommandDraft()
        faceDraft.visionJSONOutputPath = overlay.path
        XCTAssertEqual(
            StudioArtifactDiscovery.urls(
                templateID: .visionFaceDetect,
                draft: faceDraft,
                primaryOutput: nil
            ),
            [overlay]
        )

        var batchDraft = CommandDraft()
        batchDraft.visionJSONLOutput = batch.path
        XCTAssertEqual(
            StudioArtifactDiscovery.urls(
                templateID: .visionFaceBatch,
                draft: batchDraft,
                primaryOutput: nil
            ),
            [batch]
        )
    }

    func testSchemaDefaultsMatchTemplateDraftSoSurfacesDoNotDrift() {
        var draft = StudioDraft()
        draft.reset(for: .chat)
        let base = CommandCatalog.template(id: StudioMode.chat.defaultTemplateID)?.defaultDraft()
        XCTAssertEqual(draft.temperature, base?.temperature)
        XCTAssertEqual(draft.topP, base?.topP)
        XCTAssertEqual(draft.minP, base?.minP)
        XCTAssertEqual(draft.maxTokens, base?.maxTokens)
        XCTAssertEqual(draft.responseFormat, base?.responseFormat)
        XCTAssertEqual(draft.thinkingMode, base?.thinkingMode)
    }

    func testLegacyLibraryItemDecodesWithoutConversationFields() throws {
        let legacy = StudioLibraryItem(
            id: UUID(), mode: .chat, prompt: "hello there",
            inputURL: nil, outputURL: nil, createdAt: Date(), updatedAt: Date(),
            status: .completed, exitCode: 0, commandPreview: "mere.run text chat",
            outputText: "hi"
        )
        let data = try JSONEncoder().encode(legacy)
        // Nil optionals are omitted, so the encoded form matches a pre-conversation row.
        let json = try XCTUnwrap(String(data: data, encoding: .utf8))
        XCTAssertFalse(json.contains("messages"))
        XCTAssertFalse(json.contains("systemPrompt"))

        let decoded = try JSONDecoder().decode(StudioLibraryItem.self, from: data)
        XCTAssertNil(decoded.messages)
        XCTAssertFalse(decoded.isConversation)
        XCTAssertEqual(decoded.displayTitle, "hello there")
    }

    func testConversationItemRoundTripsAndTitlesFromFirstUserMessage() throws {
        let messages = [
            StudioMessage(role: .user, content: "what is swift?"),
            StudioMessage(role: .assistant, content: "A language."),
        ]
        var item = StudioLibraryItem(
            id: UUID(), mode: .chat, prompt: "",
            inputURL: nil, outputURL: nil, createdAt: Date(), updatedAt: Date(),
            status: .completed, exitCode: 0, commandPreview: "mere.run text chat",
            outputText: nil
        )
        item.messages = messages
        item.systemPrompt = "You are helpful."
        item.model = "text-chat-gemma4"

        let data = try JSONEncoder().encode(item)
        let decoded = try JSONDecoder().decode(StudioLibraryItem.self, from: data)
        XCTAssertEqual(decoded.messages, messages)
        XCTAssertEqual(decoded.systemPrompt, "You are helpful.")
        XCTAssertEqual(decoded.model, "text-chat-gemma4")
        XCTAssertTrue(decoded.isConversation)
        XCTAssertEqual(decoded.displayTitle, "what is swift?")
    }

    func testSfxStudioModeBuildsGenerateCommand() throws {
        var draft = StudioDraft()
        draft.reset(for: .sfx)
        draft.prompt = "thunder clap"

        let request = try StudioCommandAdapter.makeRequest(mode: .sfx, draft: draft, source: .contract)
        XCTAssertEqual(request.templateID, .sfxGenerate)
        let args = request.template.arguments(from: request.draft, source: .contract)
        XCTAssertEqual(Array(args.prefix(2)), ["sfx", "generate"])
        XCTAssertTrue(args.contains("thunder clap"))
        XCTAssertTrue(args.contains("--duration"))
    }

    func testSpeechCloneFlagsBuildWhenCloneMode() {
        guard let template = CommandCatalog.template(id: .speechSynthesize) else {
            return XCTFail("missing speechSynthesize template")
        }
        var draft = template.defaultDraft()
        draft.prompt = "hello"
        draft.voiceMode = "clone"
        draft.refAudioPath = "/tmp/voice.wav"
        draft.saveProfileName = "narrator"

        let args = template.arguments(from: draft, source: .contract)
        XCTAssertTrue(args.contains("--mode"))
        XCTAssertTrue(args.contains("clone"))
        XCTAssertTrue(args.contains("--ref-audio"))
        XCTAssertTrue(args.contains("/tmp/voice.wav"))
        XCTAssertTrue(args.contains("--save-profile"))
    }

    func testStudioModelInventoryParserFindsDownloadedRows() {
        let output = """
        ID                         Category        Status     Size
        ----------------------------------------------------------
        image-zimage-nano          image           installed  4.2 GB
        text-chat-gemma4           text-chat       missing    —
        vision-segment-sam31       vision-segment  installed  950 MB
        Usage restriction: vision-face-buffalo-l - non-commercial research use only
        """

        let rows = StudioModelInventoryParser.rows(from: output)

        XCTAssertEqual(rows.count, 3)
        XCTAssertEqual(rows[0].id, "image-zimage-nano")
        XCTAssertEqual(rows[0].status, "installed")
        XCTAssertEqual(rows[0].size, "4.2 GB")
        XCTAssertTrue(rows[2].isInstalled)
        XCTAssertFalse(rows[1].isInstalled)
    }

    func testModelPullTemplatePropagatesUsageTermsAcceptance() throws {
        let template = try XCTUnwrap(CommandCatalog.template(id: .modelPull))
        var draft = template.defaultDraft()
        draft.model = "vision-face-buffalo-l"
        draft.acceptModelLicense = true

        XCTAssertTrue(template.arguments(from: draft, source: .contract).contains("--accept-model-license"))
    }

    func testStudioModelMaintenanceOutputNormalizesProgressAndStaysBounded() {
        let output = StudioModelMaintenanceOutput.appendingOutput(
            "25%\r50%\r",
            to: "start\n",
            limit: 12
        )

        XCTAssertEqual(output, "art\n25%\n50%\n")
    }

    func testStudioModelCatalogMetadataEnrichesMissingInventoryRows() throws {
        let rows = StudioModelInventoryParser.rows(from: "image-zimage-turbo-4bit image missing —")
        let output = """
        {
          "models": [
            {
              "id": "image-zimage-turbo-4bit",
              "title": "Z-Image Turbo 4-bit",
              "aliases": ["image-zimage-nano"],
              "summary": "Fast local image generation.",
              "minimumUnifiedMemoryGB": 12,
              "recommendedUnifiedMemoryGB": 16,
              "supported": true,
              "reasons": [],
              "estimatedDownloadBytes": 673193610,
              "sourceRepository": "filipstrand/Z-Image-Turbo-mflux-4bit",
              "publisher": "filipstrand"
            }
          ]
        }
        """

        let metadata = StudioModelCatalogParser.metadataByID(from: output)
        let row = try XCTUnwrap(StudioModelCatalogParser.applying(metadata, to: rows).first)

        XCTAssertEqual(row.title, "Z-Image Turbo 4-bit")
        let titles = StudioModelTitles(rows: [row])
        XCTAssertEqual(titles["image-zimage-nano"], titles[row.id])
        XCTAssertEqual(metadata.count, 1)
        XCTAssertEqual(row.minimumUnifiedMemoryGB, 12)
        XCTAssertEqual(row.estimatedDownloadBytes, 673_193_610)
        XCTAssertEqual(row.publisher, "filipstrand")
        XCTAssertNotEqual(row.displayedSize, "—")
    }

    func testAgentOnboardTemplatePropagatesUsageTermsAcceptance() throws {
        let template = try XCTUnwrap(CommandCatalog.template(id: .agentOnboard))
        var draft = template.defaultDraft()
        draft.force = true
        draft.acceptModelLicense = true

        let arguments = template.arguments(from: draft, source: .contract)
        XCTAssertTrue(arguments.contains("--pull-recommended"))
        XCTAssertTrue(arguments.contains("--accept-model-license"))
    }

    func testStudioModelInventoryMarksRestrictedModels() {
        let output = """
        vision-face-buffalo-l vision-face missing 287 MB
        Usage terms: vision-face-buffalo-l - InsightFace weights are non-commercial. [model: research terms https://github.com/deepinsight/insightface#license]
        """
        let row = StudioModelInventoryParser.rows(from: output).first

        XCTAssertNotNil(row?.usageTerms)
        XCTAssertTrue(row?.usageTerms?.summary.contains("deepinsight/insightface#license") == true)
    }

    func testStudioModelInventoryParserFindsModelRoot() throws {
        let output = """
        Model Root: /Users/example/Library/Application Support/MereRun/models/image-zimage-nano
        Model ID: image-zimage-nano
        """

        let root = try XCTUnwrap(StudioModelInventoryParser.modelRoot(from: output))

        XCTAssertEqual(root.path, "/Users/example/Library/Application Support/MereRun/models/image-zimage-nano")
    }

    func testStudioRuntimeSettingsDecodesCLIJSON() throws {
        let data = """
        {
          "alias": "chat-default",
          "pinned": true,
          "ttlSeconds": 600,
          "maxContextTokens": 8192,
          "maxTokens": 512,
          "temperature": 0.4,
          "topP": 0.8,
          "minP": 0.02,
          "engineOverride": "text-chat-laguna"
        }
        """.data(using: .utf8)!

        let settings = try JSONDecoder().decode(StudioRuntimeSettings.self, from: data)

        XCTAssertEqual(settings.alias, "chat-default")
        XCTAssertTrue(settings.pinned)
        XCTAssertEqual(settings.ttlSeconds, 600)
        XCTAssertEqual(settings.maxContextTokens, 8192)
        XCTAssertEqual(settings.maxTokens, 512)
        XCTAssertEqual(settings.temperature, 0.4)
        XCTAssertEqual(settings.topP, 0.8)
        XCTAssertEqual(settings.minP, 0.02)
        XCTAssertEqual(settings.engineOverride, "text-chat-laguna")
    }

    func testModelReadinessParserFindsInstalledMissingAndUnknown() {
        let output = """
        ID Category Status Size
        image-zimage-nano image installed 4 GB
        video-ltx-av media missing 12 GB
        vision-segment-sam31 vision unsupported 7 GB
        """

        XCTAssertEqual(
            ModelReadinessParser.state(for: "image-zimage-nano", modelListOutput: output),
            .ready
        )
        XCTAssertEqual(
            ModelReadinessParser.state(for: "video-ltx-av", modelListOutput: output),
            .missingModel("video-ltx-av")
        )
        XCTAssertEqual(
            ModelReadinessParser.state(for: "vision-segment-sam31", modelListOutput: output),
            .unsupported("Sam31 can't run on this Mac.")
        )

        if case .unknown = ModelReadinessParser.state(for: "missing", modelListOutput: output) {
            // expected
        } else {
            XCTFail("Expected unknown readiness for a model absent from the list.")
        }
    }

    /// The readiness card is the first thing a new user meets, so its copy names the model the
    /// way the Models page does and says what to do next, never a CLI verb.
    func testReadinessMessagesSpeakPlainlyAndNameTheModel() {
        XCTAssertEqual(ModelReadinessState.missingModel("video-ltx2-fast").title, "Model needed")
        XCTAssertEqual(
            ModelReadinessState.missingModel("video-ltx2-fast").message(titles: .none),
            "LTX-2 Fast isn't on this Mac. Download it once and it stays."
        )
        XCTAssertEqual(ModelReadinessState.unsupported("x").title, "Can't run on this Mac")
        XCTAssertEqual(ModelReadinessState.unknown("x").title, "Couldn't check the model")
        XCTAssertEqual(ModelReadinessState.checking.message(titles: .none), "Checking whether the model is on this Mac…")
        XCTAssertEqual(ModelReadinessState.ready.message(titles: .none), "Ready to run on this Mac.")

        // Before the first probe the state is its own, never a failure: a neutral heading, and
        // the run stays blocked until the check answers.
        XCTAssertEqual(ModelReadinessState.notChecked.title, "Not checked yet")
        XCTAssertEqual(ModelReadinessState.notChecked.message(titles: .none), "The model hasn't been checked yet.")
        XCTAssertTrue(ModelReadinessState.notChecked.blocksRun)
        XCTAssertNotEqual(ModelReadinessState.notChecked, .unknown("Not checked yet."))

        // A failed check keeps the CLI's last meaningful line as detail beside the plain message.
        let failed = ModelReadinessState.unknown(MereRunController.modelListUnavailableMessage,
                                                 detail: "models root /Volumes/Models is not mounted")
        XCTAssertEqual(failed.message(titles: .none), MereRunController.modelListUnavailableMessage)
        XCTAssertEqual(failed.detail, "models root /Volumes/Models is not mounted")
        XCTAssertNil(ModelReadinessState.unknown("x").detail)
        XCTAssertEqual(StudioFailureSummary.lastMeaningfulLine(in: "warning: slow disk\nerror: no such root\n"), "No such root")
        XCTAssertNil(StudioFailureSummary.lastMeaningfulLine(in: "\n  \n"))

        let absent = ModelReadinessParser.state(for: "vision-segment-sam31", modelListOutput: "ID Category Status\n")
        XCTAssertEqual(
            absent,
            .unknown("Sam31 isn't in the model list. Check the model location in Settings, or choose another model.")
        )

        let memory = StudioModelCapability(
            modelID: "video-ltx2-fast", isSupported: false, minimumUnifiedMemoryGB: 32,
            recommendedUnifiedMemoryGB: 64, download: nil, reason: nil
        )
        XCTAssertEqual(memory.unavailableMessage(titles: .none), "LTX-2 Fast needs at least 32 GB of unified memory.")
        let unsupported = StudioModelCapability(
            modelID: "video-ltx2-fast", isSupported: false, minimumUnifiedMemoryGB: nil,
            recommendedUnifiedMemoryGB: nil, download: nil, reason: nil
        )
        XCTAssertEqual(unsupported.unavailableMessage(titles: .none), "LTX-2 Fast can't run on this Mac.")
        for message in [MereRunController.capabilitiesUnavailableMessage, MereRunController.modelListUnavailableMessage] {
            XCTAssertFalse(message.contains("CLI"), message)
            XCTAssertFalse(message.contains("capabilities"), message)
        }
    }

    func testModelCapabilitiesParserFindsSupportAndMemoryReasons() throws {
        let output = """
        Machine
          processor: M2 Max
          unifiedMemory: 32 GB
          appleSiliconMac: true

        Model capabilities
        - image-zimage-nano [supported]
          title: Image Nano
          category: image
          memory: minimum 12 GB, recommended 16 GB
          download: Hugging Face snapshot
        - image-zimage-max [unsupported]
          title: Image, realistic quality
          category: image
          memory: minimum 48 GB, recommended 64 GB
          download: Hugging Face snapshot
          reason: Requires at least 48 GB unified memory; detected 32 GB.
        """

        let capabilities = ModelCapabilitiesParser.capabilities(from: output)
        let nano = try XCTUnwrap(capabilities["image-zimage-nano"])
        let max = try XCTUnwrap(capabilities["image-zimage-max"])

        XCTAssertTrue(nano.isSupported)
        XCTAssertEqual(nano.minimumUnifiedMemoryGB, 12)
        XCTAssertNil(nano.unavailableMessage(titles: .none))
        XCTAssertFalse(max.isSupported)
        XCTAssertEqual(max.minimumUnifiedMemoryGB, 48)
        XCTAssertEqual(max.recommendedUnifiedMemoryGB, 64)
        XCTAssertEqual(
            max.unavailableMessage(titles: .none),
            "Requires at least 48 GB unified memory; detected 32 GB."
        )
    }

    func testModelCapabilitiesParserReadsJSONRecommendationReport() throws {
        let output = """
        {
          "recommendedChatModel" : {
            "modelID" : "text-chat-q36-nano"
          },
          "recommendedCodeModel" : {
            "id" : "text-code-north-mini"
          },
          "models" : [
            {
              "download" : "hugging-face",
              "id" : "text-chat-q36-nano",
              "minimumUnifiedMemoryGB" : 24,
              "reasons" : [],
              "recommendedUnifiedMemoryGB" : 32,
              "supported" : true
            },
            {
              "download" : "hugging-face",
              "id" : "text-chat-gemma4",
              "minimumUnifiedMemoryGB" : 48,
              "reasons" : [
                "Requires at least 48 GB unified memory; detected 32 GB."
              ],
              "recommendedUnifiedMemoryGB" : 64,
              "supported" : false
            }
          ]
        }
        """

        let report = ModelCapabilitiesParser.report(from: output)
        XCTAssertEqual(report.recommendedChatModelID, "text-chat-q36-nano")
        XCTAssertEqual(report.recommendedCodeModelID, "text-code-north-mini")
        let q36 = try XCTUnwrap(report.capabilitiesByID["text-chat-q36-nano"])
        let gemma = try XCTUnwrap(report.capabilitiesByID["text-chat-gemma4"])

        XCTAssertTrue(q36.isSupported)
        XCTAssertFalse(gemma.isSupported)
        XCTAssertEqual(gemma.minimumUnifiedMemoryGB, 48)
        XCTAssertEqual(
            gemma.unavailableMessage(titles: .none),
            "Requires at least 48 GB unified memory; detected 32 GB."
        )
    }

    func testAPIKeyPreviewMasking() {
        let args = ["api", "serve", "--api-key", "secret-token", "--port", "8080"]
        XCTAssertEqual(
            args.maskingSecrets(),
            ["api", "serve", "--api-key", "••••••••", "--port", "8080"]
        )
    }

    func testAPIKeyLaunchUsesEnvironmentInsteadOfArguments() throws {
        let template = try XCTUnwrap(CommandCatalog.template(id: .apiServe))
        var draft = template.defaultDraft()
        draft.apiKey = " secret-token "

        let args = template.arguments(from: draft, source: .contract)
        let env = CommandLaunchEnvironment.overrides(templateID: template.id, draft: draft)

        XCTAssertFalse(args.contains("--api-key"))
        XCTAssertFalse(args.contains("secret-token"))
        XCTAssertEqual(env["MERERUN_API_KEY"], "secret-token")
    }

    func testVisionServerUsesEnvironmentKeyAndDeclaresBatchSize() throws {
        let template = try XCTUnwrap(CommandCatalog.template(id: .visionServe))
        var draft = template.defaultDraft()
        draft.apiKey = " vision-secret "
        draft.visionServeMaxBatchSize = 12

        let args = template.arguments(from: draft, source: .contract)
        let env = CommandLaunchEnvironment.overrides(templateID: template.id, draft: draft)

        XCTAssertFalse(args.contains("--api-key"))
        XCTAssertFalse(args.contains("vision-secret"))
        assertPair(args, "--max-batch-size", "12")
        XCTAssertEqual(env["MERERUN_API_KEY"], "vision-secret")
    }

    func testModelLocationBindCanAcknowledgeModelTerms() throws {
        let template = try XCTUnwrap(CommandCatalog.template(id: .modelLocationBind))
        var draft = template.defaultDraft()
        draft.model = "vision-ground-falcon-perception"
        draft.inputPath = "/Volumes/Models/falcon"
        draft.acceptModelLicense = true

        XCTAssertEqual(
            template.arguments(from: draft, source: .contract),
            [
                "model", "location", "bind", "vision-ground-falcon-perception",
                "/Volumes/Models/falcon", "--accept-model-license"
            ]
        )
    }

    func testFusedFixtureBenchmarkIncludesSelectedInputAndCheckMode() throws {
        let template = try XCTUnwrap(CommandCatalog.template(id: .modelBenchmarkFusedFixture))
        var draft = template.defaultDraft()
        draft.inputPath = "/tmp/fused-results.jsonl"
        draft.benchmarkFixtureCheck = true

        XCTAssertEqual(
            template.arguments(from: draft, source: .contract),
            ["model", "benchmark", "fused-fixture", "/tmp/fused-results.jsonl", "--check"]
        )
    }

    func testListenDeviceListKeepsUIDSeparateFromDisplayName() {
        let devices = StudioListenDevice.parseList(
            "* BuiltInDeviceUID\tMacBook Pro Microphone\n  USBDeviceUID\tStudio USB Mic\n"
        )

        XCTAssertEqual(
            devices,
            [
                .init(uid: "BuiltInDeviceUID", name: "MacBook Pro Microphone", isDefault: true),
                .init(uid: "USBDeviceUID", name: "Studio USB Mic", isDefault: false)
            ]
        )
    }

    func testLiveTranscriptReplacesPartialsAndCommitsOnceAcrossChunks() {
        var transcript = StudioLiveTranscriptAccumulator()
        transcript.receive(#"{"protocol":1,"type":"partial","utteranceId":"u1","revision":1,"text":"hel"}"#)
        transcript.receive("\n" + #"{"protocol":1,"type":"partial","utteranceId":"u1","revision":2,"text":"hello"}"#)
        transcript.receive("\n" + #"{"protocol":1,"type":"commit","utteranceId":"u1","revision":3,"text":"hello world"}"#)
        transcript.receive("\n" + #"{"protocol":1,"type":"commit","utteranceId":"u1","revision":3,"text":"hello world"}"# + "\n")

        XCTAssertEqual(transcript.committedText, "hello world")
        XCTAssertEqual(transcript.displayText, "hello world")
        XCTAssertEqual(transcript.partialText, "")
    }

    func testLiveDiarizationAccumulatesSplitActivityEvents() throws {
        let template = try XCTUnwrap(CommandCatalog.template(id: .speechDiarizeLive))
        var draft = template.defaultDraft()
        draft.speechDiarizationLatency = "0.64"
        draft.speechDiarizationThreshold = 0.55
        XCTAssertEqual(
            template.arguments(from: draft, source: .contract),
            [
                "speech", "diarize-live", "--model", "speech-diarization-nemotron3",
                "--latency", "0.64", "--threshold", "0.55"
            ]
        )

        var activity = StudioLiveDiarizationAccumulator()
        let first = #"{"schema_version":1,"type":"activity","speaker_count":1,"audio_seconds":0.64,"segments":[{"start_seconds":0.1,"end_seconds":0.5,"speaker":"speaker_1","speaker_index":1}]}"#
        activity.receive(String(first.prefix(48)))
        XCTAssertTrue(activity.segments.isEmpty)
        activity.receive(String(first.dropFirst(48)) + "\n")
        activity.receive(#"{"schema_version":1,"type":"final","speaker_count":2,"audio_seconds":1.28}"# + "\n")

        XCTAssertEqual(activity.speakerCount, 2)
        XCTAssertEqual(activity.audioSeconds, 1.28)
        XCTAssertEqual(activity.displayText, "0.10–0.50  speaker_1")
    }

    func testOpenWebUISecretsUseEnvironmentInsteadOfArguments() throws {
        let template = try XCTUnwrap(CommandCatalog.template(id: .openWebui))
        var draft = template.defaultDraft()
        XCTAssertEqual(draft.host, "127.0.0.1")
        XCTAssertEqual(draft.openWebUIHost, "127.0.0.1")
        XCTAssertEqual(draft.openWebUIVolumeName, "open-webui-mere-run-auth")
        XCTAssertEqual(draft.openWebUIAdminEmail, "admin@example.com")
        XCTAssertTrue(draft.openWebUIAdminPassword.isEmpty)
        XCTAssertTrue(CommandLaunchEnvironment.overrides(templateID: template.id, draft: draft).isEmpty)

        draft.apiKey = " secret-token "
        draft.openWebUIAdminPassword = " admin-secret "

        let args = template.arguments(from: draft, source: .contract)
        let env = CommandLaunchEnvironment.overrides(templateID: template.id, draft: draft)

        XCTAssertFalse(args.contains("--api-key"))
        XCTAssertFalse(args.contains("--admin-password"))
        XCTAssertFalse(args.contains("secret-token"))
        XCTAssertFalse(args.contains("admin-secret"))
        XCTAssertEqual(env["MERERUN_API_KEY"], "secret-token")
        XCTAssertEqual(env["MERERUN_OPEN_WEBUI_ADMIN_PASSWORD"], " admin-secret ")
    }
}
