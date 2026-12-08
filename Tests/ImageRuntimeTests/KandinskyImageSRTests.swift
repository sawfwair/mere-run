import MereRunMLXTestSupport
import MLX
import XCTest
@testable import MereRunImageModels

final class KandinskyImageSRTests: MLXTestCase {
    func testBakedTransformerMatchesScalarReference() throws {
        let config = KandinskyImageSRConfiguration(
            axesDims: [2, 2, 4],
            bakedLatentSize: 4,
            bakedTimesteps: [0.05, 0.15],
            ffDim: 12,
            inVisualDim: 2,
            modelDim: 8,
            numVisualBlocks: 1,
            outVisualDim: 2,
            patchSize: [1, 2, 2],
            timeDim: 4,
            attentionType: "regular",
            visualCond: false,
            bakedVisualModulation: true
        )
        let block = "visual_transformer_blocks.0."
        let attention = block + "self_attention."
        var weights: [String: MLXArray] = [
            "time_embed_table": values([2, 4], 17, dtype: .float32),
            block + "visual_modulation_table": values([2, 48], 3),
            block + "xattn_bias_table": values([2, 8], 4, dtype: .float32),
            attention + "query_norm.weight": values([8], 13),
            attention + "key_norm.weight": values([8], 14),
        ]
        func linear(
            _ key: String, _ input: Int, _ output: Int, _ seed: Int, bias: Bool = true, dtype: DType = .bfloat16
        ) {
            weights[key + ".weight"] = values([output, input], seed, dtype: dtype)
            if bias { weights[key + ".bias"] = values([output], seed + 1, dtype: dtype) }
        }
        linear("visual_embeddings.in_layer", 8, 8, 2)
        linear(attention + "to_query", 8, 8, 5)
        linear(attention + "to_key", 8, 8, 7)
        linear(attention + "to_value", 8, 8, 9)
        linear(attention + "out_layer", 8, 8, 11)
        linear(block + "feed_forward.in_layer", 8, 12, 15, bias: false)
        linear(block + "feed_forward.out_layer", 12, 8, 16, bias: false)
        linear("out_layer.modulation.out_layer", 4, 16, 18, dtype: .float32)
        linear("out_layer.out_layer", 8, 8, 20)

        let transformer = try KandinskyImageSRTransformer(configuration: config, arrays: weights)
        let timestep = try config.timestepIndex(for: 0.15)
        let result = transformer.predict(values([1, 2, 4, 4], 1), timestepIndex: timestep)
        XCTAssertEqual(result.shape, [1, 2, 4, 4])
        // NumPy reference with explicit BF16 rounding at the upstream cast boundaries.
        let expected: [Float] = [
            -0.18164062, 0.8125, 0.04980469, 0.7109375, -1.34375, 2.078125, -1.3125, 1.53125,
            0.21289062, 0.64453125, -0.53515625, 1.015625, -1.078125, 1.9453125, -1.3828125, 2.28125,
            -1.2109375, 0.0559082, -1.09375, 0.28320312, 1.0546875, -1.1328125, 0.9453125, -1.0546875,
            -1.625, 0.5, -1.3515625, -0.29492188, 0.9296875, -1.03125, 1.2578125, -1.125,
        ]
        for (actual, reference) in zip(result.asType(.float32).asArray(Float.self), expected) {
            XCTAssertEqual(actual, reference, accuracy: 0.025)
        }
        XCTAssertThrowsError(try config.timestepIndex(for: 0.2))
    }

    func testTilingPadsAndAnchorsTheTrailingTile() {
        let tiles = KandinskyImageSRTiles(width: 11, height: 1, tileSize: 8, scale: 2, overlap: 0.25)
        XCTAssertEqual(tiles.rows, [0])
        XCTAssertEqual(tiles.columns, [0, 3, 6, 7])
        XCTAssertEqual(tiles.verticalWindow(row: 0), [Float](repeating: 1, count: 8))
        XCTAssertEqual(tiles.horizontalWindow(column: 3).suffix(4), [1, 1, 1, 1])

        let source = MLXArray([Float(0), 1]).reshaped(1, 1, 1, 2)
        let resized = tiles.input(source, row: 0, column: 0)
        XCTAssertEqual(resized.shape, [1, 1, 8, 8])
        let expected: [Float] = [0, 0.2265625, 0.7734375, 1, 1, 1, 1, 1]
        for row in 0..<8 {
            for (value, expected) in zip(resized[0, 0, row, 0...].asArray(Float.self), expected) {
                XCTAssertEqual(value, expected, accuracy: 1e-6)
            }
        }

        var blend = KandinskyImageSRBlend(width: 3, height: 1)
        blend.add([1, 0, 0, 1, 0, 0], top: 0, left: 0, width: 2, height: 1, wx: [1, 0.25], wy: [1])
        blend.add([0, 0, 1, 0, 0, 1], top: 0, left: 1, width: 2, height: 1, wx: [0.75, 1], wy: [1])
        XCTAssertEqual(blend.rgb, [255, 0, 0, 63, 0, 191, 0, 0, 255])
    }

    private func values(_ shape: [Int], _ seed: Int, dtype: DType = .bfloat16) -> MLXArray {
        let elements = (0..<shape.reduce(1, *)).map { Float(($0 * 13 + seed * 7) % 29 - 14) / 32 }
        return MLXArray(elements, shape).asType(dtype)
    }
}
