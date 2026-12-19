import Foundation
import MediaIO
import MereRunCore
@testable import MereRunCLI
import XCTest

final class GateSupportTests: XCTestCase {
    func testGateParsesExplicitInstalledModelQuarantine() throws {
        let gate = try Gate.parse([
            "--all-installed",
            "--require-all",
            "--skip-model",
            "vision-ocr-lighton",
        ])

        XCTAssertTrue(gate.allInstalled)
        XCTAssertTrue(gate.requireAll)
        XCTAssertEqual(gate.skipModel, "vision-ocr-lighton")
    }

    func testGateParsesTargetedInstalledModelRerun() throws {
        let gate = try Gate.parse([
            "--all-installed", "--require-all", "--only-model", "text-agent-deepseek-v4-flash",
        ])

        XCTAssertEqual(gate.onlyModel, DeepseekV4FlashResources.defaultModelId)
    }

    func testInstalledIdeogramGateUsesFixedStepsForBothCheckpoints() {
        let output = URL(fileURLWithPath: "/tmp/ideogram-gate.png")
        let models: [ModelResolver.ModelID] = [.ideogram46Dev, .ideogram46DevMLX8Bit]
        for model in models.map(\.rawValue) {
            let arguments = GateRunner.installedImageArguments(model: model, output: output)
            XCTAssertFalse(arguments.contains("--steps"), model)
        }
    }

    func testInstalledInklingMiniBaseGateUsesRawCompletion() throws {
        let arguments = GateRunner.installedTextArguments(model: Inkling2Resources.miniBaseModelID)
        let command = try TextChat.parse(Array(arguments.dropFirst(2)))
        XCTAssertEqual(command.prompt, "The first sign of spring was")
        XCTAssertNil(command.thinking)
        XCTAssertTrue(command.requireInstalled)
        XCTAssertNoThrow(try CLICapabilityGate.check(arguments: ["mere.run"] + arguments))
        XCTAssertTrue(GateRunner.installedTextArguments(model: "vision-chat-inkling-2-mini").contains("--thinking"))
    }

    func testInstalledGateOrdersDeepSeekLastAndSelectsExactRerun() throws {
        let ids = Set(ManagedModelCatalog.allSpecs.map(\.id))
        let checks = ManagedModelCatalog.allSpecs.compactMap {
            InstalledModelSmokePlans.plan(for: $0, installedIDs: ids)?.check
        }
        let ordered = try Gate.selectInstalledChecks(
            checks, installedModelIDs: ids, onlyModel: "", suite: "all"
        )
        XCTAssertEqual(ordered.last?.id, "installed-\(DeepseekV4FlashResources.defaultModelId)")
        XCTAssertEqual(ordered.count, checks.count)

        let targeted = try Gate.selectInstalledChecks(
            checks,
            installedModelIDs: ids,
            onlyModel: DeepseekV4FlashResources.defaultModelId,
            suite: "all"
        )
        XCTAssertEqual(targeted.map(\.id), ["installed-\(DeepseekV4FlashResources.defaultModelId)"])
        XCTAssertThrowsError(try Gate.selectInstalledChecks(
            checks, installedModelIDs: ids, onlyModel: "missing-model", suite: "all"
        ))
        XCTAssertThrowsError(try Gate.selectInstalledChecks(
            checks, installedModelIDs: ids, onlyModel: ",", suite: "all"
        ))
        XCTAssertThrowsError(try Gate.selectInstalledChecks(
            checks,
            installedModelIDs: ids,
            onlyModel: DeepseekV4FlashResources.defaultModelId,
            suite: "image"
        ))
    }

    func testDeepSeekGateRequiresBenchmarkCaseToPass() throws {
        let model = DeepseekV4FlashResources.defaultModelId
        let arguments = GateRunner.deepseekBenchmarkArguments(model: model)
        let tokenLimitIndex = try XCTUnwrap(arguments.firstIndex(of: "--max-tokens"))
        XCTAssertEqual(arguments[tokenLimitIndex + 1], "128")
        func report(passed: Bool, response: String) throws -> InstalledDeepSeekBenchmarkReport {
            let json = """
            {"models":[{"model":"\(model)","engine":"deepseek-v4-flash-gguf",
            "status":"completed","cases":[{"passed":\(passed),"tokensGenerated":55,
            "response":"\(response)"}]}]}
            """
            return try JSONDecoder().decode(InstalledDeepSeekBenchmarkReport.self, from: Data(json.utf8))
        }

        XCTAssertTrue(try report(passed: true, response: "NOT_IN_EVIDENCE").hasPassingResponse(for: model))
        XCTAssertFalse(try report(passed: false, response: "wrong answer").hasPassingResponse(for: model))
        XCTAssertFalse(try report(passed: true, response: " ").hasPassingResponse(for: model))
    }

    func testGateRunnerDrainsChattyChildPipesWithoutDeadlocking() async throws {
        let runner = GateRunner(
            executableURL: URL(fileURLWithPath: "/bin/sh"),
            workDirectory: FileManager.default.temporaryDirectory
        )
        let result = try await runner.exec(
            [
                "-c",
                "yes stdout | head -c 1048576; yes stderr | head -c 1048576 >&2",
            ],
            timeout: 10
        )

        XCTAssertGreaterThan(result.stdout.utf8.count, 1_000_000)
        XCTAssertGreaterThan(result.stderr.utf8.count, 1_000_000)
    }

    func testGateRunnerDoesNotMissFastChildTermination() async throws {
        let runner = GateRunner(
            executableURL: URL(fileURLWithPath: "/usr/bin/true"),
            workDirectory: FileManager.default.temporaryDirectory
        )

        for _ in 0..<50 {
            _ = try await runner.exec([], timeout: 2)
        }
    }

    func testWorldServerCleanupDoesNotWaitForProcessExit() async throws {
        let server = Process()
        server.executableURL = URL(fileURLWithPath: "/bin/sleep")
        server.arguments = ["30"]
        try server.run()

        let startedAt = Date()
        GateRunner.terminateWorldServer(server)
        XCTAssertLessThan(Date().timeIntervalSince(startedAt), 1)

        for _ in 0..<100 where server.isRunning {
            try await Task.sleep(nanoseconds: 10_000_000)
        }
        XCTAssertFalse(server.isRunning)
        GateRunner.terminateWorldServer(server)
    }

    func testEveryManagedCatalogEntryHasAnExplicitInstalledModelSmokePlan() {
        let specs = ManagedModelCatalog.allKnownSpecs
        let installedIDs = Set(specs.map(\.id))
        let missing = specs.filter {
            InstalledModelSmokePlans.plan(for: $0, installedIDs: installedIDs) == nil
        }
        let plans = specs.compactMap {
            InstalledModelSmokePlans.plan(for: $0, installedIDs: installedIDs)
        }

        XCTAssertEqual(missing.map(\.id), [])
        XCTAssertEqual(plans.count, specs.count)
        XCTAssertEqual(
            Set(plans.map(\.check.suite)),
            Set(ManagedModelCategory.allCases.map(\.rawValue))
        )
        XCTAssertEqual(
            Set(plans.map(\.check.id)),
            Set(specs.map { "installed-\($0.id)" })
        )
        XCTAssertTrue(plans.allSatisfy { !$0.check.comparesBaseline })
    }

    func testSynchformerIsCoveredOnlyByARealVideoSFXCompanionRun() throws {
        let spec = try XCTUnwrap(ManagedModelCatalog.spec(for: "sfx-woosh-synchformer"))
        let plan = try XCTUnwrap(InstalledModelSmokePlans.plan(
            for: spec,
            installedIDs: [
                "sfx-woosh-synchformer",
                "sfx-woosh-dvflow-8s",
            ]
        ))

        XCTAssertEqual(
            plan.check.requiredModels,
            ["sfx-woosh-synchformer", "sfx-woosh-dvflow-8s"]
        )
        XCTAssertTrue(plan.check.successDetail.contains("companion consumed by true inference"))
        XCTAssertTrue(plan.check.successDetail.contains("sfx video generate"))
    }

    func testLFM2VisionCompanionUsesVisionChatPrimary() throws {
        let primaryID = LFM2Resources.visionBF16ModelId
        let companionID = LFM2Resources.visionDSparkModelId
        let primary = try XCTUnwrap(ManagedModelCatalog.spec(for: primaryID))
        let companion = try XCTUnwrap(ManagedModelCatalog.spec(for: companionID))
        let installedIDs: Set<String> = [primaryID, companionID]
        let primaryPlan = try XCTUnwrap(InstalledModelSmokePlans.plan(for: primary, installedIDs: installedIDs))
        let companionPlan = try XCTUnwrap(InstalledModelSmokePlans.plan(for: companion, installedIDs: installedIDs))

        XCTAssertTrue(primaryPlan.check.successDetail.contains("text chat --image"))
        XCTAssertEqual(companionPlan.check.requiredModels, [companionID, primaryID])
        XCTAssertTrue(companionPlan.check.successDetail.contains("vision chat"))
        XCTAssertEqual(
            try Gate.selectInstalledChecks(
                [primaryPlan.check, companionPlan.check],
                installedModelIDs: installedIDs,
                onlyModel: companionID,
                suite: "all"
            ).map(\.id),
            ["installed-\(companionID)"]
        )
    }

    func testTerraMindFloodHasDirectNativeInferenceSmokePlan() throws {
        let spec = try XCTUnwrap(
            ManagedModelCatalog.spec(for: ModelResolver.ModelID.visionFloodTerraMindBase.rawValue)
        )
        let plan = try XCTUnwrap(InstalledModelSmokePlans.plan(
            for: spec,
            installedIDs: [spec.id]
        ))

        XCTAssertEqual(plan.check.id, "installed-vision-flood-terramind-base")
        XCTAssertEqual(plan.check.suite, "vision-flood")
        XCTAssertEqual(plan.check.requiredModels, [spec.id])
        XCTAssertEqual(
            plan.check.successDetail,
            "direct true inference: geo flood normalized tensor smoke"
        )
    }

    func testNemotronOmniGateRunsDirectNativeInference() throws {
        let spec = try XCTUnwrap(
            ManagedModelCatalog.spec(for: NemotronOmniResources.modelID)
        )
        let plan = try XCTUnwrap(InstalledModelSmokePlans.plan(
            for: spec,
            installedIDs: [spec.id]
        ))

        XCTAssertEqual(plan.check.suite, ManagedModelCategory.omniChat.rawValue)
        XCTAssertEqual(plan.check.requiredModels, [spec.id])
        XCTAssertEqual(
            plan.check.successDetail,
            "direct true inference: text chat through native Omni runtime"
        )
    }

    func testNewGeoFamiliesHaveDirectNativeInferenceSmokePlans() throws {
        let expectations: [(String, String)] = [
            ("vision-fire-terramind-base", "geo fire normalized tensor smoke"),
            ("vision-embed-tessera-v2-large", "geo tessera temporal embedding smoke"),
            ("vision-embed-olmoearth-v12-base", "geo olmoearth multisensor embedding smoke"),
        ]

        for (modelID, route) in expectations {
            let spec = try XCTUnwrap(ManagedModelCatalog.spec(for: modelID))
            let plan = try XCTUnwrap(InstalledModelSmokePlans.plan(for: spec, installedIDs: [modelID]))
            XCTAssertEqual(plan.check.requiredModels, [modelID])
            XCTAssertEqual(plan.check.successDetail, "direct true inference: \(route)")
        }
    }

    func testLTXTextEncoderRequiresVideoInference() throws {
        let encoder = ModelResolver.ModelID.ltxGemma3TwelveB4Bit.rawValue
        let video = ModelResolver.ModelID.ltxVideo23AVMLX.rawValue
        let spec = try XCTUnwrap(ManagedModelCatalog.spec(for: encoder))

        XCTAssertNil(InstalledModelSmokePlans.plan(for: spec, installedIDs: [encoder]))

        let plan = try XCTUnwrap(InstalledModelSmokePlans.plan(
            for: spec,
            installedIDs: [encoder, video]
        ))
        XCTAssertEqual(plan.check.requiredModels, [encoder, video])
        XCTAssertTrue(plan.check.successDetail.contains("LTX 2.3 video generation"))
    }

    func testDreamXRequiresWanAndUsesAWorldTransition() throws {
        let spec = try XCTUnwrap(ManagedModelCatalog.spec(for: "video-dreamx-world-5b-ar-mlx"))

        XCTAssertNil(InstalledModelSmokePlans.plan(
            for: spec,
            installedIDs: ["video-dreamx-world-5b-ar-mlx"]
        ))

        let plan = try XCTUnwrap(InstalledModelSmokePlans.plan(
            for: spec,
            installedIDs: [
                "video-dreamx-world-5b-ar-mlx",
                "video-wan22-ti2v-5b-mlx",
            ]
        ))
        XCTAssertEqual(
            plan.check.requiredModels,
            ["video-dreamx-world-5b-ar-mlx", "video-wan22-ti2v-5b-mlx"]
        )
        XCTAssertTrue(plan.check.successDetail.contains("world serve transition"))
    }

    func testVideoSuiteCoversDraftFullAVAndA2VidAsTrueGenerationChecks() {
        let checks = GateChecks.all.filter { $0.suite == "video" }

        XCTAssertEqual(
            checks.map(\.id),
            [
                "video-ltx23-draft",
                "video-ltx23-full-av",
                "video-ltx23-a2vid",
            ]
        )
        XCTAssertTrue(checks.allSatisfy { !$0.comparesBaseline })
    }

    func testSpeechSuiteCoversBothFileAndLiveParakeetTranscription() {
        let checks = GateChecks.all.filter { $0.suite == "speech" }

        XCTAssertTrue(checks.contains { $0.id == "stt-roundtrip" })
        XCTAssertTrue(checks.contains { $0.id == "stt-live-stream" })
        XCTAssertEqual(
            checks.first { $0.id == "stt-live-stream" }?.requiredModels,
            ["speech-tts-qwen3-1.7b-voicedesign", "speech-asr-parakeet-tdt-0.6b-v3"]
        )
    }

    func testA2VidFixtureIsDecodableAndNonSilent() throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        let url = directory.appendingPathComponent("fixture.wav")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }

        try GateRunner.writeSineWaveFixture(to: url)
        let decoded = try MediaAudioIO.decode(url, targetSampleRate: 24_000, channels: 2)
        let peak = decoded.samples.map(abs).max() ?? 0

        XCTAssertEqual(decoded.sampleRate, 24_000)
        XCTAssertEqual(decoded.channelCount, 2)
        XCTAssertGreaterThan(decoded.samples.count, 40_000)
        XCTAssertGreaterThan(peak, 0.1)
    }

    func testMusicSeparationGateUsesProfileSpecificStemSets() throws {
        XCTAssertEqual(
            try GateRunner.expectedMusicSeparationStemNames(
                for: ModelResolver.ModelID.roFormerViperX1297.rawValue
            ),
            ["vocals", "instrumental"]
        )
        XCTAssertEqual(
            try GateRunner.expectedMusicSeparationStemNames(
                for: ModelResolver.ModelID.roFormerFourStem.rawValue
            ),
            ["drums", "bass", "other", "vocals"]
        )
        XCTAssertEqual(
            try GateRunner.expectedMusicSeparationStemNames(
                for: ModelResolver.ModelID.melRoFormerDereverb.rawValue
            ),
            ["noreverb"]
        )
        XCTAssertEqual(
            try GateRunner.expectedMusicSeparationStemNames(
                for: ModelResolver.ModelID.melRoFormerDenoise.rawValue
            ),
            ["dry"]
        )
        for modelID in [
            ModelResolver.ModelID.deformerSmall,
            .deformerMedium,
            .deformerPaper,
            .deformerPaperAdv,
        ] {
            XCTAssertEqual(
                try GateRunner.expectedMusicSeparationStemNames(for: modelID.rawValue),
                DeFormerConfiguration.defaultSources
            )
        }
        XCTAssertThrowsError(
            try GateRunner.expectedMusicSeparationStemNames(for: "music-separate-unknown")
        )
    }

    func testMusicSeparationGateAllowsSilentIndividualStems() {
        XCTAssertNil(
            GateRunner.musicSeparationAudibilityFailure(
                stemPeaks: [0, 0.000_01, 0.02, 0]
            )
        )
        XCTAssertEqual(
            GateRunner.musicSeparationAudibilityFailure(
                stemPeaks: [0, 0.000_01, 0.000_1, 0]
            ),
            "music separation produced no audible stems"
        )
    }
}
