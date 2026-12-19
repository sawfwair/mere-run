import MLX
import XCTest
import MereRunMLXTestSupport
@testable import MereRunNemoChonkModel

final class NemoChonkDecoderTests: MLXTestCase {
    // Preserve the actual layer schedule, head widths and top-10 dispatch.
    // Reduce the residual width, expert count and vocabulary for local tests.
    private func decoder() -> NemoChonkModel {
        var data = [String: MLXArray]()
        var shared = [String: MLXArray]()
        for spec in NemoChonkCheckpoint.expectedTensors() where !spec.name.contains("vision") && !spec.name.contains("patch_merger") {
            let key = spec.name.hasPrefix("layers.") ? spec.name.split(separator: ".").dropFirst(2).joined(separator: ".") : spec.name
            var shape = spec.shape.map { dim in
                switch dim {
                case 262144: 16
                case 3072: 8
                case 768: 128
                case 12288: 32
                default: dim
                }
            }
            if key == "attention.wq.weight", spec.shape[0] == 3072 { shape[0] = 3072 }
            if key == "attention.q_conv1d.weight" { shape[0] = 3072 }
            if key.hasPrefix("experts.") {
                shape = [12, 128, spec.packed ? 16 : 4]
            }
            if key == "gate.weight" || key == "router_biases" { shape[0] = 12 }
            let identity = key + "\(shape)"
            if let existing = shared[identity] { data[spec.name] = existing; continue }
            let value: MLXArray
            if spec.packed {
                value = MLXArray.full(shape, values: MLXArray(UInt32(0x22222222)))
            } else if spec.dtype == .uint8 {
                value = MLXArray.full(shape, values: MLXArray(UInt8(121)))
            } else if key.hasSuffix("norm.weight") {
                value = MLXArray.ones(shape, dtype: .bfloat16)
            } else {
                let count = shape.reduce(1, *)
                let base = MLXArray(0..<count).asType(.float32)
                value = (sin(base * 0.37 + 1) * 0.08).reshaped(shape).asType(spec.dtype)
            }
            eval(value)
            data[spec.name] = value
            shared[identity] = value
        }
        return NemoChonkModel(weights: Weights(storage: data))
    }

    func testAll72SlotsAndCachedDecode() throws {
        let model = decoder()
        let x = model.embed(MLXArray([Int32(1), 3, 5]))
        let whole = try model.forward(x, cache: NemoChonkCache())
        eval(whole)
        let cache = NemoChonkCache()
        _ = try model.forward(x[..<1], cache: cache, logits: false)
        _ = try model.forward(x[1..<2], cache: cache, logits: false)
        let last = try model.forward(x[2...], cache: cache)
        XCTAssertEqual(last.shape, [1, 1, 16])
        XCTAssertGreaterThan(abs(last).max().item(Float.self), 0.01)
        XCTAssertLessThan(abs(whole - last).max().item(Float.self), 0.02)
        XCTAssertEqual(cache.layers[5].keys?.shape, [3, 256])
        XCTAssertEqual(cache.layers[0].state?.shape, [24, 128, 64])
    }

    func testSparseIndexerAcrossCacheBoundary() {
        let model = decoder()
        let mixer = model.weights.group("layers.5.attention")
        let x = model.embed(MLXArray([Int32(1), 3, 5, 7]))
        let full = mixer.sparse(x, MixerCache(), limit: 2)
        let cache = MixerCache()
        let first = mixer.sparse(x[..<2], cache, limit: 2)
        let second = mixer.sparse(x[2...], cache, limit: 2)
        let chunked = concatenated([first, second], axis: 0)
        XCTAssertLessThan(abs(chunked - full).max().item(Float.self), 0.01)
        XCTAssertEqual(cache.indexKeys?.shape, [4, 128])
    }
}
