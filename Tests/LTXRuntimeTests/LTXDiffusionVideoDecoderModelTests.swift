import Foundation
import MLX
import MLXNN
import MLXRandom
import MereRunMLXTestSupport
@testable import MereRunLTXModel
import XCTest

final class LTXDiffusionVideoDecoderModelTests: MLXTestCase {
    func testNativeParameterLayoutMatchesOfficialDecoderInventory() {
        let parameters = Dictionary(
            uniqueKeysWithValues: LTXDiffusionVideoDecoder().parameters().flattened()
        )
        XCTAssertEqual(parameters.count, 407)
        XCTAssertEqual(parameters["conv_in.weight"]?.shape, [2_048, 128])
        XCTAssertEqual(parameters["det_stages.0.blocks.0.attn.to_q.weight"]?.shape, [2_048, 2_048])
        XCTAssertEqual(parameters["upsamples.3.proj.weight"]?.shape, [2_048, 512])
        XCTAssertEqual(parameters["diff_blocks.7.scale_shift_table"]?.shape, [7, 256])
        XCTAssertEqual(parameters["shared_adaln.proj.weight"]?.shape, [1_792, 384])
        XCTAssertEqual(parameters["conv_out.weight"]?.shape, [48, 256])
    }

    func testNattenShiftedBoundaryWindowsMatchOfficialSemantics() {
        let bounds = ltxDiffVAEWindowBounds(length: 8, kernel: 5)
        XCTAssertEqual(bounds.starts, [0, 0, 0, 1, 2, 3, 3, 3])
        XCTAssertEqual(bounds.ends, [5, 5, 5, 6, 7, 8, 8, 8])
    }

    func testStudioFramePlanBoundsLargeDiffusionActivations() {
        let tokens = 256 * 384
        let plan = LTXDiffVAEFrameTile.plan(frames: 121, tokensPerFrame: tokens, kernel: 11)
        XCTAssertEqual(plan.flatMap { $0.core }, Array(0..<121))
        XCTAssertEqual(plan.first?.source.lowerBound, 0)
        XCTAssertEqual(plan.last?.source, 110..<121)
        for tile in plan {
            XCTAssertLessThan(tile.source.count * tokens * 256, Int(Int32.max))
            let windows = ltxDiffVAEWindowBounds(length: tile.source.count, kernel: 11)
            for (frame, local) in zip(tile.core, tile.localRows) {
                XCTAssertEqual(windows.starts[local] + tile.source.lowerBound, min(max(frame - 5, 0), 110))
            }
        }
    }

    func testDiffusionBlocksPreserveFullVolumeAcrossSmallTiles() {
        MLXRandom.seed(981)
        let shape = [2, 17, 3, 4, 64]
        let context = MLXRandom.normal(shape)
        let modulation = MLXRandom.normal([2, 7, 64]) * 0.1
        let tiles = LTXDiffVAEFrameTile.plan(frames: 17, tokensPerFrame: 24, kernel: 11, tokenBudget: 72)
        var whole = MLXRandom.normal(shape)
        var parts = tiles.map { whole[0..., $0.core, 0..., 0..., 0...] }
        for _ in 0..<2 {
            let block = LTXDiffVAEDiffusionBlock(channels: 64, contextChannels: 64, kernel: (11, 3, 3))
            whole = block(whole, context: context, modulation: modulation)
            parts = block.evaluateTiles(tiles, inputs: parts, context: context, modulation: modulation)
            let tiled = MLX.concatenated(parts, axis: 1)
            XCTAssertEqual(tiled.shape, whole.shape)
            XCTAssertLessThan(MLX.max(MLX.abs(tiled - whole)).item(Float.self), 2e-4)
        }
    }

    func testMetalAbsoluteRotationMatchesMLXWithTemporalOffset() throws {
        guard Device.defaultDevice().deviceType == .gpu else { throw XCTSkip("Requires Metal") }
        MLXRandom.seed(21)
        let source = MLXRandom.normal([2, 13, 17, 19, 4, 64]).asType(.bfloat16)
        for offset in [0, 53] {
            let actual = ltxDiffVAEAbsoluteRoPE(source, frameOffset: offset)
            let reference = ltxDiffVAEAbsoluteRoPE(source, frameOffset: offset, useMetal: false)
            XCTAssertTrue(MLX.all(actual .== reference).item(Bool.self))
        }
    }

    func testMetalNeighborhoodAttentionMatchesMLXReference() throws {
        MLXRandom.seed(73)
        let shape = [1, 3, 4, 5, 1, 64]
        let sourceQuery = MLXRandom.normal(shape)
        let sourceKey = MLXRandom.normal(shape)
        let sourceValue = MLXRandom.normal(shape)
        for dtype in [DType.float32, .bfloat16, .float16] {
            let query = sourceQuery.asType(dtype)
                * MLXArray(1 / Float(64).squareRoot()).asType(dtype)
            let key = sourceKey.asType(dtype)
            let value = sourceValue.asType(dtype)
            guard let accelerated = LTXDiffVAEMetalNeighborhoodAttention.apply(
                query: query,
                key: key,
                value: value,
                kernel: (3, 3, 3)
            ) else {
                throw XCTSkip("The custom DiffVAE neighborhood-attention kernel requires a Metal GPU.")
            }
            // Keep the oracle independent of Metal's optional reduced-precision SDPA.
            MLX.eval(accelerated)
            let reference = Device.withDefaultDevice(.cpu) {
                let result = ltxDiffVAENeighborhoodAttention(
                    query: query.asType(.float32),
                    key: key.asType(.float32),
                    value: value.asType(.float32),
                    kernel: (3, 3, 3),
                    scoreBudget: 1 << 25
                )
                MLX.eval(result)
                return result
            }
            let maximumError = MLX.max(MLX.abs(accelerated.asType(.float32) - reference)).item(Float.self)
            XCTAssertLessThan(maximumError, dtype == .float32 ? 2e-4 : 2e-2, "\(dtype)")
        }
    }
}
