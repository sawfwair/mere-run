import AudioTTS
import Foundation
import MereRunCore
import XCTest
@testable import MereRunCLI

final class Drama3SynthesisTests: XCTestCase {
    func testNativeChunkDefaultsAndFrameOverrides() throws {
        let output = URL(fileURLWithPath: "/tmp/speech.wav")
        let args = ["Hello", "-o", output.path, "--model", "speech-tts-drama-3", "--stream"]
        let plan = try SpeechSynthesize.parse(args).synthesisPlan(outputURL: output)
        XCTAssertEqual(plan.request.temperature, 1)
        XCTAssertEqual(plan.streamingOptions?.chunkTokenInterval, 7)
        for limit in [1, 4096] {
            let updated = try SpeechSynthesize.parse(args + ["--max-new-tokens", "\(limit)", "--temperature", "0.6",
                                                             "--stream-chunk-tokens", "25"]).synthesisPlan(outputURL: output)
            XCTAssertEqual(updated.request.maxNewTokens, limit)
            XCTAssertEqual(updated.request.temperature, 0.6)
            XCTAssertEqual(updated.streamingOptions?.chunkTokenInterval, 25)
        }
        for limit in ["0", "4097"] {
            XCTAssertThrowsError(try SpeechSynthesize.parse(args + ["--max-new-tokens", limit]).synthesisPlan(outputURL: output))
        }
        let other = try SpeechSynthesize.parse(["Hello", "-o", output.path, "--max-new-tokens", "50"])
        XCTAssertThrowsError(try other.synthesisPlan(outputURL: output))
    }

    func testManagedAndLocalRoutingAndLocalOnlyAPI() throws {
        let selection = try SpeechSynthesisModelSelection.resolve("speech-tts-drama-3")
        XCTAssertEqual(selection.backend, .drama3)
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Data(#"{"model_type":"fish_omni"}"#.utf8).write(to: root.appendingPathComponent("config.json"))
        XCTAssertEqual(try SpeechSynthesisModelSelection.resolve(root.path).backend, .drama3)
        for model in ["speech-tts-drama-3", root.path] {
            let plan = try APIServerContract.speechPlan(from: OpenAIAudioSpeechRequest(model: model, input: "Hello"))
            XCTAssertThrowsError(try plan.modelSelection())
            let report = try XCTUnwrap(CLICapabilityGate.evaluate(commandLine: [
                "speech", "synthesize", "<|speaker:0|> [laughs] Hello", "--model", model,
                "--output", "scene.wav", "--seed", "42", "--stream", "--max-new-tokens", "2048"
            ])).report
            XCTAssertEqual(report.family, "drama3")
            XCTAssertTrue(report.violations.isEmpty)
            let clone = try XCTUnwrap(CLICapabilityGate.evaluate(commandLine: [
                "speech", "synthesize", "Hello", "--model", model, "--mode", "clone",
                "--ref-audio", "reference.wav", "--ref-text", "Exact words", "--output", "clone.wav", "--max-new-tokens", "4096"
            ])).report
            XCTAssertEqual(clone.family, "drama3-clone")
            XCTAssertTrue(clone.violations.isEmpty)
        }
    }

    func testPinnedLicensedCatalogAndMemoryAdmission() throws {
        let spec = try XCTUnwrap(ManagedModelCatalog.spec(for: "speech-tts-drama-3"))
        XCTAssertEqual(spec.upstreamRevision, "dd64a85cd82e9521f7202610ede97b367fc83946")
        XCTAssertEqual(spec.hubFallback?.repoId, "Sawfwair/DRAMA-3-MLX-4bit")
        XCTAssertEqual(spec.hubFallback?.revision, "543e9d0829856cc0657fa0fd6bb2903015c094fb")
        XCTAssertEqual(spec.estimatedDownloadBytes, 27_408_247_610)
        let patterns = Set(try XCTUnwrap(spec.hubFallback?.patterns))
        XCTAssertTrue(patterns.contains("drama3-q4-*.safetensors"))
        XCTAssertFalse(patterns.contains("model-*.safetensors"))
        XCTAssertTrue(Set([
            "LICENSE", "Notice", "SHA256SUMS", "drama3-quantization.json",
            "model.safetensors.index.json", "codec.pth", "DRAMA3_EXTENDED_RESULTS.json"
        ]).isSubset(of: patterns))
        XCTAssertEqual(spec.validationKind, .drama3TTS)
        XCTAssertFalse(spec.runtimeAutoDownloadAllowed)
        XCTAssertNotNil(spec.usageRestriction)
        XCTAssertEqual(spec.apiAvailability, .cliOnly)
        XCTAssertEqual(ManagedModelCapabilityCatalog.descriptor(for: spec.id)?.minimumUnifiedMemoryGB, 32)
        XCTAssertEqual(ManagedModelCapabilityCatalog.descriptor(for: spec.id)?.recommendedUnifiedMemoryGB, 36)
        let manifest = MereRunModelManifest.template(for: .drama3TTS)
        XCTAssertEqual(manifest.engine, .drama3TTS)
        XCTAssertEqual(CLIInferenceAdmissionClassifier.request(arguments: [
            "mere.run", "speech", "synthesize", "Hello", "--model", spec.id, "--output", "out.wav"
        ]), MachineInferenceRequest(label: "speech synthesize", resourceClass: .standard))
    }
}
