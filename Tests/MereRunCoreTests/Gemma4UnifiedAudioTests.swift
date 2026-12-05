import Foundation
import MLX
import XCTest
@testable import MereRunCore

final class Gemma4UnifiedAudioTests: MereRunCoreTestCase {
    private func frontend() throws -> Gemma4UnifiedAudioConfig {
        try JSONDecoder().decode(Gemma4UnifiedAudioConfig.self, from: Data("""
        {"audio_samples_per_token":640,"output_proj_dims":640,"rms_norm_eps":0.000001}
        """.utf8))
    }

    func testFramesKeepOrderAndPadOnlyTheFinalBlock() throws {
        let config = try frontend()
        try config.validate()
        let samples = (0..<642).map(Float.init)
        let frames = config.frames(from: samples)
        XCTAssertEqual(config.tokenCount(for: 640), 1)
        XCTAssertEqual(frames.shape, [1, 2, 640])
        XCTAssertEqual(frames.asArray(Float.self), samples + Array(repeating: 0, count: 638))
    }

    func testExpandedPromptKeepsTwoClipsInTheirOriginalTurns() throws {
        let tokens = [1, 8, 2, 8, 3]
        let expected = [1, 6, 8, 8, 7, 2, 6, 8, 8, 8, 7, 3]
        XCTAssertEqual(try Gemma4UnifiedAudioPrompt.expand(tokens, marker: 8, counts: [2, 3], context: 13, begin: 6, end: 7), expected)
        XCTAssertThrowsError(try Gemma4UnifiedAudioPrompt.expand(tokens, marker: 8, counts: [2, 3], context: 12, begin: 6, end: 7))
        XCTAssertThrowsError(try Gemma4UnifiedAudioPrompt.expand(tokens, marker: 8, counts: [2], context: 13, begin: 6, end: 7))
    }

    func testPackedProjectionMatchesNormalizedAffineMatmul() throws {
        let config = try frontend()
        let directory = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: directory) }
        let resources = Gemma4Resources(rootURL: directory)
        let hiddenSize = 8
        let prefix = "model.embed_audio.embedding_projection."
        let dense = MLXArray((0..<(hiddenSize * 640)).map { Float($0 % 17 - 8) / 16 }).reshaped(hiddenSize, 640)
        let packed = quantized(dense, groupSize: 64, bits: 4)
        let biases = try XCTUnwrap(packed.biases)
        let shard = "model-00002-of-00002.safetensors"
        let tensors = [prefix + "weight": packed.wq, prefix + "scales": packed.scales, prefix + "biases": biases]
        try MLX.save(arrays: tensors, url: directory.appending(path: shard))
        var weightMap = Dictionary(uniqueKeysWithValues: tensors.keys.map { ($0, shard) })
        weightMap["unused.weight"] = "model-00001-of-00002.safetensors"
        let index = HFSafetensorsIndex(metadata: nil, weightMap: weightMap)
        try JSONEncoder().encode(index).write(to: resources.modelIndexURL)
        let projector = try Gemma4UnifiedAudioWeights.load(from: resources, frontend: config, hiddenSize: hiddenSize)
        let frames = config.frames(from: (0..<1000).map { Float($0 % 13 - 6) / 10 })
        let expected = quantizedMM(frames * rsqrt(mean(square(frames), axis: -1, keepDims: true) + 0.000001),
                                   packed.wq, scales: packed.scales, biases: biases, groupSize: 64, bits: 4)
        let actual = projector(frames)
        XCTAssertEqual(actual.shape, [1, 2, hiddenSize])
        for (value, reference) in zip(actual.asArray(Float.self), expected.asArray(Float.self)) {
            XCTAssertEqual(value, reference, accuracy: 0.0001)
        }
    }
}
