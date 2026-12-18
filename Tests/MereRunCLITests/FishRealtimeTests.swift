import AudioCodecs
import Foundation
import MLX
import MereRunCore
import MereRunMLXTestSupport
import XCTest
@testable import AudioFishRealtimeModel
@testable import MereRunCLI

final class FishRealtimeTests: MLXTestCase {
    func testResidentAndConcurrentOptions() throws {
        let thinker = ["--model", "speech-fish-realtime1-mini-thinker"]
        let paired = thinker + ["--atd-model", "speech-fish-realtime1-mini-atd"]
        XCTAssertTrue(try SpeechRealtime.parse(["--resident"]).resident)
        XCTAssertThrowsError(try SpeechRealtime.parse(["--resident", "--input", "a.wav"]))
        XCTAssertThrowsError(try SpeechRealtime.parse(["--resident", "--expert-cache", "cache"]))
        XCTAssertThrowsError(try SpeechRealtime.parse(thinker + ["--resident", "--paced"]))
        XCTAssertThrowsError(try SpeechRealtime.parse(thinker + ["--live"]))
        XCTAssertThrowsError(try SpeechRealtime.parse(paired + ["--live", "--paced"]))
        XCTAssertThrowsError(try SpeechRealtime.parse(thinker + ["--resident", "--atd-model", thinker[1]]))
        #if os(macOS)
        XCTAssertTrue(try SpeechRealtime.parse(paired + ["--live"]).live)
        #endif
        let args = paired + ["--resident", "--paced", "--expert-cache", "/tmp/packed"]
        let command = try SpeechRealtime.parse(args)
        XCTAssertEqual(command.expertCache, "/tmp/packed")
        XCTAssertTrue(command.paced)
        let gate = try XCTUnwrap(CLICapabilityGate.evaluate(commandLine: ["speech", "realtime"] + args))
        XCTAssertTrue(gate.report.violations.isEmpty)
    }

    func testLookaheadAndSegmentOwnershipAcrossBlocks() throws {
        let stride = FishTurnDetector.stride
        let pcm = (0..<(3 * stride + 240)).map(Float.init)
        var buffer = FishSegmentBuffer()
        buffer.append(Array(pcm.prefix(stride)))
        XCTAssertNil(buffer.window)
        buffer.append(Array(pcm[stride..<(2 * stride + 240)]))
        XCTAssertEqual(buffer.window, Array(pcm.prefix(stride + 240)))
        XCTAssertNil(buffer.advance(commit: false))
        XCTAssertEqual(buffer.window, Array(pcm[stride..<(2 * stride + 240)]))
        XCTAssertEqual(buffer.advance(commit: true), Array(pcm.prefix(2 * stride)))
        buffer.compact()
        XCTAssertNil(buffer.window)
        buffer.append(Array(pcm.dropFirst(2 * stride + 240)))
        XCTAssertEqual(buffer.window, Array(pcm.suffix(stride + 240)))
        XCTAssertEqual(buffer.advance(commit: true), Array(pcm[(2 * stride)..<(3 * stride)]))
    }

    func testExpertCacheRoundTripCorruptionAndInvalidation() throws {
        let files = FileManager.default
        let root = files.temporaryDirectory.appending(path: UUID().uuidString)
        try files.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? files.removeItem(at: root) }
        let shard = "shard.safetensors"
        for name in [shard, "config.json", "model.safetensors.index.json"] {
            try Data([1]).write(to: root.appending(path: name))
        }
        let directory = root.appending(path: "cache")
        func makeCache() throws -> FishExpertCache {
            try FishExpertCache(directory: directory, root: root, shards: [shard])
        }
        let cache = try makeCache()
        let values = MLXArray((0..<512).map(Float.init)).reshaped(2, 4, 64).asType(.bfloat16)
        let bank = FishExpertCache.Bank(name: "gate_up_proj", shape: values.shape, fused: true, dtype: values.dtype)
        let pack = { try FishModel.packExperts(values, fused: true) }
        let first = try cache.tensors(bank, pack: pack)
        XCTAssertFalse(first.hit)
        let second = try makeCache().tensors(bank) { throw FishError("Unexpected repack") }
        XCTAssertTrue(second.hit)
        XCTAssertEqual(first.arrays.count, second.arrays.count)
        for (a, b) in zip(first.arrays, second.arrays) {
            XCTAssertEqual(a.shape, b.shape)
            XCTAssertEqual(a.dtype, b.dtype)
            XCTAssertEqual(a.asData(access: .copy).data, b.asData(access: .copy).data)
        }
        let path = try XCTUnwrap(files.subpathsOfDirectory(atPath: directory.path).first { $0.hasSuffix(".q4") })
        let file = directory.appending(path: path)
        var bytes = try Data(contentsOf: file)
        bytes[0] ^= 1
        try bytes.write(to: file)
        XCTAssertFalse(try cache.tensors(bank, pack: pack).hit)
        try Data([0]).write(to: file)
        XCTAssertFalse(try cache.tensors(bank, pack: pack).hit)
        try Data([2, 3]).write(to: root.appending(path: shard))
        XCTAssertFalse(try makeCache().tensors(bank, pack: pack).hit)
        try Data([4]).write(to: root.appending(path: "config.json"))
        XCTAssertFalse(try makeCache().tensors(bank, pack: pack).hit)
    }

    func testFileAndLiveOptions() throws {
        let atd = try SpeechRealtime.parse(["--input", "call.wav", "--playing"])
        XCTAssertEqual(atd.model, ManagedModelID.fishRealtimeATD.rawValue)
        XCTAssertThrowsError(try SpeechRealtime.parse([]))
        XCTAssertThrowsError(try SpeechRealtime.parse(["--live", "--input", "a.wav"]))
        XCTAssertThrowsError(try SpeechRealtime.parse(["--input", "a.wav", "--max-tokens", "10"]))
        let args = ["--model", "fishaudio/realtime1-mini-thinker", "--input", "call.wav"]
        XCTAssertThrowsError(try SpeechRealtime.parse(args + ["--playing"]))
        XCTAssertThrowsError(try SpeechRealtime.parse(args + ["--temperature", "-1"]))
        XCTAssertThrowsError(try SpeechRealtime.parse(args + ["--max-tokens", "0"]))
        let thinker = try SpeechRealtime.parse(args + ["--atd-model", atd.model, "--temperature", "0"])
        XCTAssertEqual(thinker.atdModel, atd.model)
        XCTAssertEqual(thinker.temperature, 0)
    }

    func testManagedModelsAreExplicitAndRouted() throws {
        for id in [ManagedModelID.fishRealtimeATD, .fishRealtimeThinker] {
            let atd = id == .fishRealtimeATD
            let spec = try XCTUnwrap(ManagedModelCatalog.spec(for: id.rawValue))
            let source = try XCTUnwrap(spec.hubFallback)
            XCTAssertEqual(source.revision.count, 40)
            XCTAssertEqual(source.patterns.filter { $0.hasSuffix(".safetensors") }.count, atd ? 2 : 15)
            XCTAssertEqual(source.patterns.contains("tokenizer.json"), !atd)
            XCTAssertEqual(spec.usageRestriction?.terms.first?.license, "Fish Audio Community License 1.1")
            XCTAssertFalse(spec.runtimeAutoDownloadAllowed)
            XCTAssertEqual(spec.apiAvailability, .cliOnly)
            XCTAssertEqual(spec.defaultCLICommands, ["speech realtime"])
            XCTAssertEqual(MereRunModelManifest.template(for: id).supports, atd ? [.turnDetection] : [.audioUnderstanding])
            let args = ["speech", "realtime", "-m", id.rawValue, "--input", "speech.wav"]
            let result = try XCTUnwrap(CLICapabilityGate.evaluate(commandLine: args))
            XCTAssertEqual(result.report.family, atd ? "atd" : "thinker")
            XCTAssertTrue(result.report.violations.isEmpty)
            XCTAssertNotNil(CLIInferenceAdmissionClassifier.request(arguments: ["mere.run"] + args))
        }
    }

    func testAudioWindowsAndCalibration() throws {
        let mel = MelSpectrogram()
        let floor: Float = -6.5584025
        let frame = mel.nonCentered(Array(repeating: 0, count: FishTurnDetector.window), dropLast: false, floor: floor)
        XCTAssertEqual(frame.shape, [1, 128, 32])
        XCTAssertEqual(frame[0, 0, 0].item(Float.self), (floor + 4) / 4, accuracy: 1e-6)
        let clip = try FishThinker.features(Array(repeating: 0, count: 16000), mel: mel)
        XCTAssertEqual(clip.shape, [1, 128, 97])
        XCTAssertEqual(clip[0, 0, 0].item(Float.self), -1.5, accuracy: 1e-6)
        XCTAssertEqual(FishAudioEncoder.tokens(frames: 97), 13)
        XCTAssertEqual(FishAudioEncoder.tokens(frames: 101), 14)
        XCTAssertEqual(FishAudioEncoder.tokens(frames: 300), 39)
        XCTAssertThrowsError(try FishThinker.features([.nan], mel: mel))
    }

    func testEncoderPreservesCausalBlockPrefix() throws {
        let encoder = FishAudioEncoder(output: 16, width: 16, heads: 2, depth: 2, channels: 4)
        let x = MLXArray.ones([1, 128, 100])
        let y = try encoder(x)
        let long = try encoder(MLX.concatenated([x, MLXArray.zeros([1, 128, 200])], axis: 2))
        XCTAssertEqual(long.shape, [1, 39, 16])
        XCTAssertLessThan(MLX.abs(y - long[0..., ..<13]).max().item(Float.self), 1e-4)
        let names = Set(encoder.parameters().flattened().map(\.0))
        XCTAssertTrue(names.contains("layers.0.self_attn.k_proj.bias"))
        XCTAssertTrue(names.contains("conv_out.weight"))
    }

    func testPackedExpertsPreserveGateUpOrderAcrossExperts() throws {
        let values = (0..<512).map { (index: Int) -> Float in
            let rowStart = (index / 64) * 16
            return Float(rowStart + index % 16)
        }
        let bank = MLXArray(values).reshaped(2, 4, 64)
        let parts = try FishModel.packExperts(bank, fused: true)
        XCTAssertEqual(parts.count, 6)
        for i in 0..<2 {
            let start = i * 3
            let decoded = MLX.dequantized(parts[start], scales: parts[start + 1], biases: parts[start + 2],
                                          groupSize: 64, bits: 4)
            XCTAssertEqual(decoded.shape, [2, 2, 64])
            let rows = (2 * i)..<(2 * i + 2)
            let expected: MLXArray = bank[0..., rows]
            let difference: MLXArray = decoded - expected
            XCTAssertLessThan(MLX.abs(difference).max().item(Float.self), 1e-4)
        }
    }

    func testEagerEndCancellationConfirmationAndTimeout() {
        var d = TurnDecoder()
        XCTAssertEqual(d.decode(.end), .silent)
        XCTAssertEqual(d.decode(.taken), .taken)
        XCTAssertEqual(d.decode(.taken), .speech)
        XCTAssertEqual(d.decode(.eager), .eager)
        XCTAssertEqual(d.decode(.speech), .resumed)
        XCTAssertEqual(d.decode(.eager), .eager)
        XCTAssertEqual(d.decode(.eager), .silent)
        XCTAssertEqual(d.decode(.thirdParty), .thirdParty)
        XCTAssertEqual(d.decode(.silent), .end)
        XCTAssertFalse(d.active)
        XCTAssertEqual(d.decode(.resumed), .speech)
        for _ in 0..<5 { XCTAssertEqual(d.decode(.silent), .silent) }
        XCTAssertEqual(d.decode(.silent), .end)
    }

    func testAggregationPoolsSuppressesAndRearms() {
        var d = TurnDecoder()
        let weak = [0.65, 0, 0, 0, 0, 0.35, 0, 0]
        XCTAssertEqual(d.aggregate(.silent, probabilities: weak), .silent)
        XCTAssertEqual(d.aggregate(.silent, probabilities: weak), .eager)
        XCTAssertEqual(d.aggregate(.silent, probabilities: weak), .silent)
        XCTAssertEqual(d.aggregate(.speech, probabilities: [0, 1, 0, 0, 0, 0, 0, 0]), .speech)
        XCTAssertEqual(d.aggregate(.eager, probabilities: [0, 0, 0, 0, 0, 1, 0, 0]), .eager)
    }

    func testThinkerReturnsOnlyTheVisibleReply() {
        XCTAssertEqual(FishThinker.visibleReply("unfinished"), "")
        XCTAssertEqual(FishThinker.visibleReply("internal</think>\n\nHello."), "Hello.")
        XCTAssertEqual(FishThinker.visibleReply("</think>\n<tool_call>abc</tool_call>"), "<tool_call>abc</tool_call>")
    }
}
