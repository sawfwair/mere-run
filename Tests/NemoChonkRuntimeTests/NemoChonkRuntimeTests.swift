import Foundation
import MLX
import MereRunMLXTestSupport
import XCTest
@testable import MereRunNemoChonkModel

final class NemoChonkRuntimeTests: MLXTestCase {
    func testOriginalShardHeaders() throws {
        guard let path = ProcessInfo.processInfo.environment["MERERUN_NEMOCHONK_CHECKPOINT_ROOT"] else {
            throw XCTSkip("Set MERERUN_NEMOCHONK_CHECKPOINT_ROOT to validate the original checkpoint headers.")
        }
        let weights = try NemoChonkCheckpoint.read(root: URL(fileURLWithPath: path), metadataOnly: true)
        XCTAssertTrue(weights.isEmpty)
    }

    func testMegatronLayerNumbers() {
        let layout = NemoChonkCheckpoint.expectedTensors()
        let names = Set(layout.map(\.name))
        XCTAssertEqual(names.count, layout.count)
        XCTAssertEqual(layout.filter { $0.name.hasSuffix(".gate.weight") }.count, 28)
        XCTAssertEqual(layout.filter { $0.name.hasSuffix("indexer.wk.weight") }.count, 8)
        XCTAssertTrue(names.contains("layers.5.experts.w1.weight"))
        XCTAssertFalse(names.contains("layers.6.experts.w1.weight"))
        XCTAssertTrue(names.contains("layers.71.ffn.ffn.w2.weight"))
    }

    func testDeltaAppliesDecayOnlyOnceAndReadsAfterAllUpdates() {
        let cache = MixerCache()
        let v = MLXArray([Float(2), 4, 8, 1, 2, 3]).reshaped(2, 1, 3, 1)
        func run(_ values: MLXArray, _ state: MixerCache) -> MLXArray {
            let n = values.dim(0)
            return Weights.delta(q: .ones([n, 1, 1]), k: .ones([n, 1, 3, 1]), v: values,
                                 decay: MLXArray.ones([n, 1]) * 0.5, beta: MLXArray.ones([n, 1, 3]) * 0.5, cache: state)
        }
        // First token goes through 1, 2.5, 5.25. Next starts at 2.625.
        let expected: [Float] = [5.25, 2.453125]
        XCTAssertEqual(run(v, MixerCache()).asArray(Float.self), expected)
        XCTAssertEqual(run(v[..<1], cache).item(Float.self), expected[0])
        XCTAssertEqual(run(v[1...], cache).item(Float.self), expected[1])
    }

    func testConvolutionCarriesThreeRawInputs() {
        let layer = Weights(storage: ["k_conv1d.weight": MLXArray([Float(1), 2, 3, 4]).reshaped(1, 4)])
        let cache = MixerCache()
        let x = MLXArray([Float(1), 2, 3, 4]).reshaped(4, 1) / 10
        let full = layer.convolve(x, "k", MixerCache())
        let a = layer.convolve(x[..<3], "k", cache)
        let b = layer.convolve(x[3...], "k", cache)
        XCTAssertEqual(full.asArray(Float.self), concatenated([a, b], axis: 0).asArray(Float.self))
        XCTAssertEqual(b.item(Float.self), 3 / (1 + exp(-3)), accuracy: 1e-5)
    }

    func testRoutingBiasOnlyChangesSelection() {
        let (ids, weights) = Weights.route(MLXArray([Float(0), 0, 2]), bias: MLXArray([Float(0), 1, 0]), count: 2)
        let selected = ids.asArray(Int32.self)
        XCTAssertEqual(Set(selected), [1, 2])
        let values = weights.asArray(Float.self)
        XCTAssertEqual(values.reduce(0, +), 3.16, accuracy: 1e-5)
        let otherScore: Float = 1 / (1 + exp(Float(-2)))
        let expected: Float = 3.16 * 0.5 / (0.5 + otherScore)
        XCTAssertEqual(values[selected.firstIndex(of: 1)!], expected, accuracy: 1e-5)
    }

    func testPackedMXFP4GatherAndE8M0Scales() {
        // Low nibble 2 = 1, high nibble 4 = 2. The second expert has twice the scale.
        let packed = MLXArray(Array(repeating: UInt8(0x42), count: 2 * 32 * 64)).reshaped(2, 32, 64)
        let scales = stacked([MLXArray.ones([32, 4], dtype: .uint8) * 127,
                              MLXArray.ones([32, 4], dtype: .uint8) * 128], axis: 0).asType(.uint8)
        let layer = Weights(storage: ["experts.w1.weight": packed.view(dtype: .uint32), "experts.w1.weight_scale": scales])
        let x = MLXArray.ones([1, 1, 1, 128], dtype: .bfloat16)
        let out = layer.experts(x, "w1", MLXArray([Int32(1), 0]).reshaped(1, 2))
        XCTAssertEqual(out.shape, [1, 2, 1, 32])
        XCTAssertEqual(out[0, 0, 0, 0].item(Float.self), 384)
        XCTAssertEqual(out[0, 1, 0, 0].item(Float.self), 192)
    }

    func testRoutedUpProjectionBeforeAndAfterSquaredReLU() {
        // Probe alternating nibbles across all 24 scale groups in a w1 row.
        // A uniform input would hide a reversal within each packed byte.
        let row: [UInt8] = (0..<384).map { i in UInt8((2 * i % 16) * 17 + 16) }
        let scales = (0..<24).map { UInt8(125 + $0 % 5) }
        let weights = MLXArray(Array(repeating: row, count: 32).flatMap { $0 })
        let layer = Weights(storage: [
            "experts.w1.weight": weights.reshaped(1, 32, 384).view(dtype: .uint32),
            "experts.w1.weight_scale": MLXArray(Array(repeating: scales, count: 32).flatMap { $0 }).reshaped(1, 32, 24),
        ])
        let e2m1: [Float] = [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6]
        var input = [Float](repeating: 0, count: 24 * 768)
        var expected = [Float]()
        for group in 0..<24 {
            let offset = group.isMultiple(of: 2) ? group % 16 : 16 + group % 16
            let probe: Float = group == 7 ? 4 : 1
            input[group * 768 + group * 32 + offset] = probe
            expected.append(probe * e2m1[offset % 16] * exp2(Float(scales[group]) - 127))
        }
        let x = MLXArray(input).reshaped(24, 1, 1, 768).asType(.bfloat16)
        let up = layer.experts(x, "w1", MLXArray.zeros([24, 1], dtype: .int32))
        let actual = up[0..., 0, 0, 0].asType(.float32).asArray(Float.self)
        XCTAssertEqual(actual, expected)
        let activated = Weights.activate(up)[0..., 0, 0, 0].asType(.float32).asArray(Float.self)
        for (i, value) in expected.enumerated() {
            let positive = max(0, 16 * tanh(value / 16))
            let squared = positive * positive
            XCTAssertEqual(activated[i], squared, accuracy: squared * 0.005)
        }
    }

    func testMergedImageGridAndNormalization() {
        let image = NemoChonkImage(rgba: Array(repeating: [UInt8(0), 0, 0, 0], count: 29).flatMap { $0 },
                                   width: 29, height: 1)
        XCTAssertEqual(image.pixels.shape, [28, 56, 3])
        XCTAssertEqual(image.pixels[0, 0, 0].item(Float.self), (1 - 0.48145466) / 0.26862954, accuracy: 0.01)
        let angles = NemoChonkModel.angles(height: 2, width: 2)
        XCTAssertEqual(angles[2, 0, 0].item(Float.self), 1)
        XCTAssertEqual(angles[1, 0, 32].item(Float.self), pow(10000, -1.0 / 64), accuracy: 1e-5)
    }
}
