import XCTest
import MLX
import MereRunMLXTestSupport
@testable import MereRunInkling2Model

final class Inkling2BandedPrefillTests: MLXTestCase {
    func testGlobalBandedPrefillMatchesDenseAttentionWithRaggedTiles() throws {
        try compareWithDenseAttention(rows: 33, lengths: [33, 257, 8_213], local: false)
    }

    func testSlidingBandedPrefillMatchesDenseAttentionAtWindowBoundary() throws {
        try compareWithDenseAttention(rows: 256, lengths: [256, 1_024, 1_279], local: true)
        try compareWithDenseAttention(rows: 33, lengths: [1_057, 1_271], local: true)
    }

    func testMiniBaseFullChunkWithCachedHistory() throws {
        try compareWithDenseAttention(rows: 1_024, lengths: [2_048], local: false)
        try compareWithDenseAttention(rows: 1_024, lengths: [2_047], local: true)
    }

    #if os(macOS)
    func testLongDecodeAndRaggedTailMatchDenseAttention() throws {
        try XCTSkipUnless(Device.defaultDevice().deviceType == .gpu)
        let length = 8_197, width = 128, heads = 24, extent = 1_024
        func input(_ shape: [Int], _ seed: UInt64) -> MLXArray {
            (MLXRandom.normal(shape, key: MLXRandom.key(seed)) * 0.5).asType(.bfloat16)
        }
        let keys = input([1, 8, length, width], 1)
        let values = input([1, 8, length, width], 2)
        let profiles = input([16, extent], 3)
        for rows in [1, 8] {
            let query = input([1, rows, heads, width], 4)
            let states = input([1, rows, heads, 16], 5)
            let sinks = input([1, rows, heads], 6)
            let gate = input([1, rows, heads * width], 7)
            let actual = Inkling2SplitAttention.apply(query: query, keys: keys, values: values, states: states,
                profiles: profiles, sinks: sinks, gate: gate, window: 0, packQueryRows: false)
            let mask = Inkling2AttentionMask(.init(offset: length - rows, queryCount: rows, keyStart: 0,
                                                   keyCount: length, extent: extent, local: false))
            let indices = broadcast(mask.relativeIndices, to: [1, heads, rows, length])
            let relative = matmul(states.asType(.float32), profiles.asType(.float32)).transposed(0, 2, 1, 3)
            let bias = MLX.where(mask.withinExtent, takeAlong(relative, indices, axis: -1), MLXArray(Float(0)))
            let dense = Inkling2Math.groupedAttention(query: query, keys: keys, values: values, bias: bias,
                                                      allowed: mask.allowed, sinks: sinks)
            let expected = (dense.asType(.float32) * sigmoid(gate.asType(.float32))).asType(.bfloat16)
            XCTAssertLessThan(abs(actual.asType(.float32) - expected.asType(.float32)).max().item(Float.self), 0.003)
        }
    }
    #endif

    private func compareWithDenseAttention(rows: Int, lengths: [Int], local: Bool) throws {
        #if os(macOS)
        try XCTSkipUnless(Device.defaultDevice().deviceType == .gpu, "Banded attention uses Metal.")
        try XCTSkipUnless(GPU.deviceInfo().architecture == "applegpu_g17s", "Banded attention requires NAX.")
        let heads = 6, kvHeads = 2, width = 128, extent = 1_024
        func input(_ shape: [Int], seed: UInt64, scale: Float = 0.5) -> MLXArray {
            (MLXRandom.normal(shape, key: MLXRandom.key(seed)) * scale).asType(.bfloat16)
        }
        let query = input([1, rows, heads, width], seed: 1)
        let relative = input([1, rows, heads, extent], seed: 2, scale: 1).asType(.float32)
        let sinks = input([1, heads, rows], seed: 3).asType(.float32).transposed(0, 2, 1)
        for length in lengths {
            let keys = input([1, length, kvHeads, width], seed: 4).transposed(0, 2, 1, 3)
            let values = input([1, length, kvHeads, width], seed: 5).transposed(0, 2, 1, 3)
            let mask = Inkling2AttentionMask(.init(offset: length - rows, queryCount: rows, keyStart: 0,
                                                   keyCount: length, extent: extent, local: local))
            let indices = broadcast(mask.relativeIndices, to: [1, heads, rows, length])
            let relativeInHeadOrder = relative.transposed(0, 2, 1, 3)
            let bias = MLX.where(mask.withinExtent, takeAlong(relativeInHeadOrder, indices, axis: -1), MLXArray(Float(0)))
            let expected = Inkling2Math.groupedAttention(query: query, keys: keys, values: values, bias: bias,
                                                         allowed: mask.allowed, sinks: sinks)
            let actual = Inkling2BandedPrefill.apply(query: query, keys: keys, values: values,
                                                     relative: relative, sinks: sinks, window: local ? extent : 0)
            XCTAssertEqual(actual.shape, expected.shape)
            let error = abs(actual.asType(.float32) - expected.asType(.float32)).max().item(Float.self)
            XCTAssertLessThan(error, 0.01, "\(length) keys")
        }
        #else
        throw XCTSkip("Banded attention uses Metal.")
        #endif
    }
}
