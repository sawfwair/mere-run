import Foundation
import MLX
import XCTest
import MereRunMLXTestSupport
@testable import MereRunGemmaModel

final class EmbeddingGemma2MediaTests: MLXTestCase {
    struct Tensor: Decodable { let shape: [Int]; let values: [Float] }
    struct Vision: Decodable {
        let weights: [String: Tensor]
        let pixels: [[[Float]]]
        let positions: [[Int]]
        let expected: [[Float]]
    }
    struct Audio: Decodable {
        let weights: [String: Tensor]
        let features: [[[Float]]]
        let mask: [Bool]
        let expected: [[Float]]
    }
    struct Fixture: Decodable {
        let textHiddenSize: Int
        let visionConfig: EmbeddingGemma2VisionConfig
        let audioConfig: EmbeddingGemma2AudioConfig
        let vision: Vision
        let audio: Audio
        enum CodingKeys: String, CodingKey {
            case textHiddenSize = "text_hidden_size", visionConfig = "vision_config", audioConfig = "audio_config", vision, audio
        }
    }
    private func fixture() throws -> Fixture {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        return try JSONDecoder().decode(Fixture.self, from: Data(contentsOf: root.appending(path: "MereRunCoreTests/Fixtures/EmbeddingGemma2/media.json")))
    }
    private func arrays(_ weights: [String: Tensor]) -> [String: MLXArray] {
        weights.mapValues { MLXArray($0.values, $0.shape) }
    }
    func testVisionMatchesUpstreamWithAxialPositionsAndPadding() throws {
        let f = try fixture()
        let model = try EmbeddingGemma2VisionModel(config: f.visionConfig, textHiddenSize: f.textHiddenSize,
            tensors: arrays(f.vision.weights), dtype: .float32)
        let result = try model(pixels: MLXArray(f.vision.pixels.flatMap { $0.flatMap { $0 } }, [1, 16, 12]), positions: f.vision.positions)
        eval(result)
        XCTAssertEqual(result.shape, [2, 8])
        for (a, b) in zip(result.asArray(Float.self), f.vision.expected.flatMap({ $0 })) { XCTAssertEqual(a, b, accuracy: 0.00002) }
    }
    func testGemma4VisionTowerMatchesReferenceWithNeutralClippingAndStandardization() throws {
        let f = try fixture()
        let base = f.visionConfig
        let config = EmbeddingGemma2VisionConfig(
            modelType: base.modelType, hiddenSize: base.hiddenSize, intermediateSize: base.intermediateSize,
            numHiddenLayers: base.numHiddenLayers, numAttentionHeads: base.numAttentionHeads,
            numKeyValueHeads: base.numKeyValueHeads, headDim: base.headDim, patchSize: base.patchSize,
            poolingKernelSize: base.poolingKernelSize, positionEmbeddingSize: base.positionEmbeddingSize, rmsNormEps: base.rmsNormEps,
            standardize: true, useClippedLinears: true, hiddenActivation: base.hiddenActivation,
            ropeParameters: .init(ropeTheta: base.ropeParameters.ropeTheta, ropeType: "default")
        )
        var weights = arrays(f.vision.weights)
        for key in EmbeddingGemma2VisionModel.tensorShapes(config: config, textHiddenSize: f.textHiddenSize).keys {
            if key.hasSuffix("_min") { weights[key] = MLXArray(-Float.infinity) }
            if key.hasSuffix("_max") { weights[key] = MLXArray(Float.infinity) }
        }
        weights["vision_tower.std_bias"] = MLXArray.zeros([base.hiddenSize])
        weights["vision_tower.std_scale"] = MLXArray.ones([base.hiddenSize])
        let model = try EmbeddingGemma2VisionModel(towerConfig: config, textHiddenSize: f.textHiddenSize,
            tensors: weights, dtype: .float32)
        let result = try model(pixels: MLXArray(f.vision.pixels.flatMap { $0.flatMap { $0 } }, [1, 16, 12]), positions: f.vision.positions)
        eval(result)
        XCTAssertEqual(result.shape, [2, 8])
        for (a, b) in zip(result.asArray(Float.self), f.vision.expected.flatMap({ $0 })) { XCTAssertEqual(a, b, accuracy: 0.00002) }
    }

    func testAudioMatchesUpstreamWithClippingPartialChunksAndCausalConvolution() throws {
        let f = try fixture()
        let model = try EmbeddingGemma2AudioModel(config: f.audioConfig, textHiddenSize: f.textHiddenSize,
            tensors: arrays(f.audio.weights), dtype: .float32)
        let result = try model(features: MLXArray(f.audio.features.flatMap { $0.flatMap { $0 } }, [1, 13, 128]), validFrames: f.audio.mask)
        eval(result)
        XCTAssertEqual(result.shape, [3, 8])
        for (a, b) in zip(result.asArray(Float.self), f.audio.expected.flatMap({ $0 })) { XCTAssertEqual(a, b, accuracy: 0.00002) }
    }
    func testVisionRejectsIncompleteAndDuplicatePoolingGrids() throws {
        let f = try fixture()
        let model = try EmbeddingGemma2VisionModel(config: f.visionConfig, textHiddenSize: f.textHiddenSize,
            tensors: arrays(f.vision.weights), dtype: .float32)
        let pixels = MLXArray(f.vision.pixels.flatMap { $0.flatMap { $0 } }, [1, 16, 12])
        var positions = f.vision.positions
        positions[1] = positions[0]
        XCTAssertThrowsError(try model(pixels: pixels, positions: positions))
        positions = f.vision.positions
        positions[0] = [-1, -1]
        XCTAssertThrowsError(try model(pixels: pixels, positions: positions))
        XCTAssertThrowsError(try model(pixels: MLXArray(Float(0)), positions: positions))
    }

    func testMediaCheckpointRejectsMissingShapeMismatchedAndUnexpectedTensors() throws {
        let f = try fixture()
        var weights = arrays(f.vision.weights)
        weights.removeValue(forKey: "vision_tower.patch_embedder.input_proj.weight")
        XCTAssertThrowsError(try EmbeddingGemma2VisionModel(config: f.visionConfig, textHiddenSize: 8, tensors: weights))
        weights = arrays(f.vision.weights)
        weights["embed_vision.embedding_projection.weight"] = MLXArray.zeros([7, 8])
        XCTAssertThrowsError(try EmbeddingGemma2VisionModel(config: f.visionConfig, textHiddenSize: 8, tensors: weights))
        weights = arrays(f.vision.weights)
        weights["extra"] = MLXArray(Float(1))
        XCTAssertThrowsError(try EmbeddingGemma2VisionModel(config: f.visionConfig, textHiddenSize: 8, tensors: weights))
        XCTAssertThrowsError(try EmbeddingGemma2AudioModel(config: f.audioConfig, textHiddenSize: 8, tensors: arrays(f.audio.weights), dtype: .float16))
    }
}
