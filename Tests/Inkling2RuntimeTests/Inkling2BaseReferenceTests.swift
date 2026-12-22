import Foundation
import MLX
import MereRunMLXTestSupport
import XCTest
@testable import MereRunInkling2Model

final class Inkling2BaseReferenceTests: MLXTestCase {
    #if os(macOS)
    func testConcurrentSessionsRestoreCacheLimitAfterLastExit() {
        let original = Memory.cacheLimit
        Inkling2Allocator.enter()
        let bound = min(original, 4 * 1_024 * 1_024 * 1_024)
        XCTAssertEqual(Memory.cacheLimit, bound)
        Inkling2Allocator.enter()
        Inkling2Allocator.leave()
        XCTAssertEqual(Memory.cacheLimit, bound)
        Inkling2Allocator.leave()
        XCTAssertEqual(Memory.cacheLimit, original)
    }
    #endif

    private func loadModel() throws -> Inkling2Model {
        let root = try XCTUnwrap(ProcessInfo.processInfo.environment["MERERUN_TEST_INKLING2_BASE_CHECKPOINT"])
        let url = URL(fileURLWithPath: root)
        let config = try Inkling2Configuration.decode(Data(contentsOf: url.appendingPathComponent("config.json")))
        let model = try Inkling2Model(config: config, weights: Inkling2Weights(root: url))
        XCTAssertTrue(model.usePackedExperts)
        return model
    }

    func testUpstreamLogits() throws {
        guard let path = ProcessInfo.processInfo.environment["MERERUN_TEST_INKLING2_BASE_REFERENCE"] else {
            throw XCTSkip("Provide the reference directory from scripts/inkling2-base-reference.py.")
        }
        let model = try loadModel()
        let root = URL(fileURLWithPath: path)
        for name in ["paris", "ocean", "gold", "blue", "lighthouse"] {
            func array(_ suffix: String, _ dtype: DType) throws -> MLXArray {
                let data = try Data(contentsOf: root.appendingPathComponent(name + suffix))
                return MLXArray(data, [data.count / 4], dtype: dtype)
            }
            let ids = try array(".ids", .int32)
            let length = ids.size
            if name == "lighthouse" { XCTAssertGreaterThanOrEqual(length, 256) }
            let input = try model.embeddings(ids.reshaped(1, length))
            if name == "gold" || name == "blue" {
                let pixels = try array(".pixels", .float32).reshaped(169, 40, 40, 3)
                let features = try model.imageFeatures(pixels: pixels, rows: 13, columns: 13)
                input[0, ..<169, 0...] = features.asType(input.dtype)
            }
            let cache = model.makeCache()
            var last: MLXArray?
            let chunk = model.prefillChunkSize(for: length)
            for start in stride(from: 0, to: length, by: chunk) {
                let part = input[0..., start..<min(start + chunk, length), 0...]
                let logits = try model.forward(embeddings: part, cache: cache)
                eval(logits)
                last = logits
            }
            let actual = try XCTUnwrap(last).flattened()
            let expected = try array(".hf", .float32)
            XCTAssertEqual(actual.size, 200_058)
            XCTAssertEqual(actual.shape, expected.shape)
            let rmse = sqrt(square(actual - expected).mean()).item(Float.self)
            let p = expected - expected.logSumExp()
            let kl = (exp(p) * (p - (actual - actual.logSumExp()))).sum().item(Float.self)
            XCTAssertEqual(actual.argMax().item(Int.self), expected.argMax().item(Int.self), name)
            XCTAssertLessThan(rmse, 0.5, name)
            XCTAssertLessThan(kl, 0.03, name)
        }
    }
}
