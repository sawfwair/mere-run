import XCTest
import AudioCore
import AudioTTS
import MereRunCore
import MereRunContract
@testable import MereRunCLI

final class SpeechSynthesizeCommandParsingTests: XCTestCase {
    func testBreezeSelectionUsesManagedIDAndIdentifiesLocalCheckpoint() throws {
        let managed = try SpeechSynthesisModelSelection.resolve("speech-tts-breeze-2")
        XCTAssertEqual(managed.backend, .breeze)
        XCTAssertNil(managed.modelPath)
        let apiPlan = try APIServerContract.speechPlan(from: OpenAIAudioSpeechRequest(
            model: "speech-tts-breeze-2", input: "Hello"
        ))
        XCTAssertEqual(try apiPlan.modelSelection().backend, .breeze)

        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        try Data(#"{"model_type":"breeze"}"#.utf8).write(to: directory.appendingPathComponent("config.json"))
        let local = try SpeechSynthesisModelSelection.resolve(directory.path)
        XCTAssertEqual(local.modelID, "speech-tts-breeze-2")
        XCTAssertEqual(local.modelPath, directory.path)
        XCTAssertEqual(local.backend, .breeze)
    }

    func testCLIAndAPIUseEquivalentDefaultAndExplicitSynthesisPlans() throws {
        let output = URL(fileURLWithPath: "/fixture/output.wav")
        let defaults = try SpeechSynthesize.parse(["hello", "--output", output.path])
        let apiDefaults = try APIServerContract.speechPlan(from: OpenAIAudioSpeechRequest(input: "hello"))
        XCTAssertEqual(try defaults.synthesisPlan(outputURL: output), try apiDefaults.synthesisPlan(outputURL: output))

        let description = "A deep, confident voice with crisp articulation. Use a friendly pace."
        let explicit = try SpeechSynthesize.parse([
            "hello", "--output", output.path, "--voice", description, "--temperature", "0.7"
        ])
        let apiExplicit = try APIServerContract.speechPlan(from: OpenAIAudioSpeechRequest(
            model: "tts-1", input: "hello", voice: "onyx", instructions: "Use a friendly pace.", temperature: 0.7
        ))
        XCTAssertEqual(try explicit.synthesisPlan(outputURL: output), try apiExplicit.synthesisPlan(outputURL: output))
        XCTAssertEqual(try apiExplicit.modelSelection().modelID, "speech-tts-qwen3-1.7b-voicedesign")
    }

    func testAPIInputTrimmingAndCLITextPreservationRemainExplicit() throws {
        let output = URL(fileURLWithPath: "/fixture/output.wav")
        let cli = try SpeechSynthesize.parse(["  hello  ", "--output", output.path])
        let api = try APIServerContract.speechPlan(from: OpenAIAudioSpeechRequest(input: "  hello  "))
        XCTAssertEqual(try cli.synthesisPlan(outputURL: output).request.text, "  hello  ")
        XCTAssertEqual(try api.synthesisPlan(outputURL: output).request.text, "hello")
    }

    func testQuietStreamingStillEmitsTokensWhenJSONProgressIsRequested() throws {
        let output = URL(fileURLWithPath: "/fixture/output.wav")
        let cli = try SpeechSynthesize.parse([
            "hello", "--output", output.path, "--stream", "--quiet", "--progress-json", "--stream-chunk-tokens", "17"
        ])
        let plan = try cli.synthesisPlan(outputURL: output)
        XCTAssertEqual(plan.streamingOptions?.emitTokenEvents, true)
        XCTAssertEqual(plan.streamingOptions?.chunkTokenInterval, 17)
        XCTAssertEqual(plan.exportPlan.options.format, .float32)
    }

    func testBreezeSeedAndCFGPassThroughCLIAndAPI() throws {
        let output = URL(fileURLWithPath: "/fixture/output.wav")
        let cli = try SpeechSynthesize.parse([
            "(laugh) Hello", "--output", output.path, "--model", "speech-tts-breeze-2",
            "--seed", "42", "--cfg-scale", "3.5"
        ])
        let request = try cli.synthesisPlan(outputURL: output).request
        XCTAssertEqual(request.seed, 42)
        XCTAssertEqual(request.cfgScale, 3.5)

        let api = try APIServerContract.speechPlan(from: OpenAIAudioSpeechRequest(
            model: "speech-tts-breeze-2", input: "(laugh) Hello", seed: 42, cfg_scale: 3.5
        ))
        XCTAssertEqual(try api.synthesisPlan(outputURL: output).request, request)
    }

    func testBreezeCFGRejectsInvalidValuesBeforeModelLoading() async throws {
        let output = URL(fileURLWithPath: "/tmp/breeze-cfg-invalid.wav")
        for value in ["nan", "inf", "-1", "20.1"] {
            let cli = try SpeechSynthesize.parse([
                "Hello", "--output", output.path, "--model", "speech-tts-breeze-2", "--cfg-scale=\(value)"
            ])
            do { try await cli.run(); XCTFail("Invalid CFG scale was accepted") }
            catch SpeechSynthesisError.invalidInput(let field, _) { XCTAssertEqual(field, .cfgScale) }
        }
        XCTAssertThrowsError(try APIServerContract.speechPlan(from: OpenAIAudioSpeechRequest(
            model: "speech-tts-breeze-2", input: "Hello", cfg_scale: .infinity
        )))
    }

    func testBreezeControlsAreRejectedForQwen() async throws {
        let cli = try SpeechSynthesize.parse([
            "Hello", "--output", "/tmp/qwen-seed-invalid.wav", "--seed", "42"
        ])
        do { try await cli.run(); XCTFail("Qwen accepted a Breeze-only seed") }
        catch { XCTAssertTrue(String(describing: error).contains("Breeze TTS 2")) }
        XCTAssertThrowsError(try APIServerContract.speechPlan(from: OpenAIAudioSpeechRequest(
            input: "Hello", cfg_scale: 4
        )))
        XCTAssertThrowsError(try APIServerContract.speechPlan(from: OpenAIAudioSpeechRequest(
            model: "missing-speech-fixture", input: "Hello", seed: 42
        )))
        let request = TTSRequest(text: "Hello", seed: 42, outputURL: URL(fileURLWithPath: "/tmp/unused.wav"))
        do {
            _ = try await Qwen3TTSGenerator().generateAudio(request)
            XCTFail("Direct Qwen request accepted a Breeze seed")
        } catch SpeechSynthesisError.invalidInput(let field, _) {
            XCTAssertEqual(field, .seed)
        }
    }

    func testInvalidScalarsFailBeforeModelLookupAndOutputCreation() async throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer {
            if FileManager.default.fileExists(atPath: directory.path) {
                try? FileManager.default.removeItem(at: directory)
            }
        }
        let output = directory.appendingPathComponent("output.wav")
        for temperature in ["nan", "inf", "-1", "2.1"] {
            let cli = try SpeechSynthesize.parse([
                "hello", "--output", output.path, "--model", "missing-speech-fixture", "--temperature=\(temperature)"
            ])
            do {
                try await cli.run()
                XCTFail("Invalid temperature was accepted")
            } catch SpeechSynthesisError.invalidInput(let field, _) {
                XCTAssertEqual(field, .temperature)
            }
            XCTAssertFalse(FileManager.default.fileExists(atPath: directory.path))
        }
        let invalidStream = try SpeechSynthesize.parse([
            "hello", "--output", output.path, "--model", "missing-speech-fixture", "--stream", "--stream-chunk-tokens", "0"
        ])
        do { try await invalidStream.run(); XCTFail("Invalid stream interval was accepted") }
        catch SpeechSynthesisError.invalidInput(let field, _) { XCTAssertEqual(field, .streamChunkTokens) }
        XCTAssertFalse(FileManager.default.fileExists(atPath: directory.path))
    }

    func testSpeechSynthesizeDefaultsToStyleMode() throws {
        let cmd = try SpeechSynthesize.parse([
            "Hello from mere.run",
            "--output", "/tmp/out.wav",
        ])

        XCTAssertEqual(cmd.mode, .style)
        XCTAssertEqual(cmd.language, "auto")
        XCTAssertNil(cmd.profile)
        XCTAssertNil(cmd.refAudio)
        XCTAssertNil(cmd.refText)
        XCTAssertNil(cmd.saveProfile)
        XCTAssertFalse(cmd.stream)
        let stream = try SpeechSynthesize.parse(["Hello", "--output", "/tmp/out.wav", "--stream"])
        let plan = try stream.synthesisPlan(outputURL: URL(fileURLWithPath: stream.output))
        XCTAssertEqual(plan.streamingOptions?.chunkTokenInterval, 25)
    }

    func testSpeechSynthesizeParsesCloneModeOptions() throws {
        let cmd = try SpeechSynthesize.parse([
            "Clone this text",
            "--output", "/tmp/out.wav",
            "--mode", "clone",
            "--profile", "narrator",
            "--ref-audio", "/tmp/ref.wav",
            "--ref-text", "reference transcript",
            "--language", "en",
            "--save-profile", "my-clone",
        ])

        XCTAssertEqual(cmd.mode, .clone)
        XCTAssertEqual(cmd.profile, "narrator")
        XCTAssertEqual(cmd.refAudio, "/tmp/ref.wav")
        XCTAssertEqual(cmd.refText, "reference transcript")
        XCTAssertEqual(cmd.language, "en")
        XCTAssertEqual(cmd.saveProfile, "my-clone")
    }

    func testSpeechSynthesizeParsesStreamingOptions() throws {
        let cmd = try SpeechSynthesize.parse([
            "Stream this",
            "--output", "/tmp/out.wav",
            "--stream",
            "--stream-chunk-tokens", "30",
        ])

        XCTAssertTrue(cmd.stream)
        XCTAssertEqual(cmd.streamChunkTokens, 30)
    }

    func testSpeechSynthesizeRejectsLegacyHFCacheFlags() {
        XCTAssertThrowsError(
            try SpeechSynthesize.parse([
                "Hello",
                "--output", "/tmp/out.wav",
                "--hf-hub-cache", "/tmp/hf/hub",
            ])
        )
    }
}

extension SpeechSynthesizeCommandParsingTests {
    func testPhononSelectionAndAPIControls() throws {
        let selected = try SpeechSynthesisModelSelection.resolve("speech-tts-phonon-31m")
        XCTAssertEqual(selected.backend, .phonon)
        let plan = try APIServerContract.speechPlan(from: OpenAIAudioSpeechRequest(model: selected.modelID, input: "Hello", seed: 42))
        XCTAssertEqual(try plan.modelSelection().backend, .phonon)
        let output = URL(fileURLWithPath: "/tmp/phonon-test.wav")
        XCTAssertNoThrow(try PhononGenerator.validate(plan.synthesisPlan(outputURL: output).request))
        for request in [
            OpenAIAudioSpeechRequest(model: selected.modelID, input: "Hello", voice: "alloy"),
            OpenAIAudioSpeechRequest(model: selected.modelID, input: "Hello", instructions: "Speak softly"),
            OpenAIAudioSpeechRequest(model: selected.modelID, input: "Hello", speed: 2),
            OpenAIAudioSpeechRequest(model: selected.modelID, input: "Hello", cfg_scale: 4)
        ] { XCTAssertThrowsError(try APIServerContract.speechPlan(from: request)) }
        var request = TTSRequest(text: "Hello", outputURL: output)
        XCTAssertNoThrow(try PhononGenerator.validate(request))
        request.language = "fr"
        XCTAssertThrowsError(try PhononGenerator.validate(request))
        request.language = "en"; request.voiceDescription = "Whisper"
        XCTAssertThrowsError(try PhononGenerator.validate(request))
        request.voiceDescription = ""; request.speaker = "ryan"
        XCTAssertThrowsError(try PhononGenerator.validate(request))
        request.speaker = nil; request.voiceMode = .clone
        XCTAssertThrowsError(try PhononGenerator.validate(request))
    }

    func testLocalPhononConfigRoutesToPhonon() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Data(#"{"model_type":"gradium_phonon_tts"}"#.utf8).write(to: root.appendingPathComponent("config.json"))
        let selected = try SpeechSynthesisModelSelection.resolve(root.path)
        XCTAssertEqual(selected.backend, .phonon)
        XCTAssertEqual(selected.modelPath, root.path)
        let capability = MereRunCapabilityCatalog.speechSynthesize
        let invocation = MereRunCommandInvocation(capability: capability, arguments: ["Hello", "--model", root.path, "-o", "/tmp/a.wav"])
        let family = ModelFamilyIdentifier.identify(capabilityID: capability.id, model: root.path, invocation: invocation)
        XCTAssertEqual(family, .family("phonon"))
    }
}
