#if os(macOS)
import MereRunDecode
import MereRunMLXTestSupport
import Metal
@testable import MereRunLFM3Model
import MLX
import XCTest

final class LFM3MetalTests: MLXTestCase {
    func testExactTopKWithTiesAndBranchSpecificRepetition() throws {
        guard LFM3MetalQ4.supported else { throw XCTSkip("Requires Apple family 10 Metal") }
        let gpu = try LFM3Metal(device: XCTUnwrap(MTLCreateSystemDefaultDevice()))
        let sampler = try LFM3MetalSampling(gpu.device)
        let tree = LFM3Tree(.init(tokens: [1, 2, 3, 2], parents: [-1, 0, 0, 1], logProbabilities: [0, -1, -2, -3]))
        let n = 128_000
        let logits = try LFM3Buffer(gpu.device, bytes: 4 * n * 4)
        var raw = (0..<n).map { Float(($0 * 1771) % 8192) / 1024 - 6 }
        raw.replaceSubrange(0...3, with: [4.3, 5.1, 4.8, 4.7])
        let config = GenerationConfig(temperature: 0.1, topK: 50, topP: 1, repetitionPenalty: 2, repetitionContextSize: 3)
        for k in [1, 16, 50, 64] {
            logits.write(Array(repeating: raw, count: 4).flatMap { $0 })
            try gpu.submit { pass in
                sampler.penalize(pass, logits: logits, config: config, history: [0, 0], tree: tree)
                sampler.select(pass, logits: logits, rows: 4, vocabulary: n, k: k)
            }
            let ids = sampler.ids.read(UInt32.self, count: 4 * k)
            let values = sampler.values.read(Float.self, count: 4 * k)
            for (index, path) in tree.paths.enumerated() {
                let repeated = Set(([0, 0] + path.map { tree.tokens[$0] }).suffix(3))
                var scores = raw
                for id in repeated { scores[id] /= 2 }
                let best = scores.indices.sorted {
                    scores[$0] == scores[$1] ? $0 < $1 : scores[$0] > scores[$1]
                }.prefix(k)
                let range = (index * k)..<((index + 1) * k)
                XCTAssertEqual(ids[range].map(Int.init), Array(best))
                XCTAssertEqual(Array(values[range]), best.map { scores[$0] })
            }
        }
    }

    func testAttentionBlockMergeAgreesWithDirectAttention() throws {
        guard LFM3MetalQ4.supported else { throw XCTSkip("Requires Apple family 10 Metal") }
        let gpu = try LFM3Metal(device: XCTUnwrap(MTLCreateSystemDefaultDevice()))
        func values(_ count: Int, multiplier: Int) throws -> LFM3Buffer {
            let buffer = try LFM3Buffer(gpu.device, bytes: count * 2)
            buffer.write((0..<count).map { Float16(($0 * multiplier) % 1009 - 504) / 256 })
            return buffer
        }
        let query = try values(16 * 2048, multiplier: 531)
        let kv = try values(1280 * 1024, multiplier: 183)
        let nodes = try LFM3Buffer(gpu.device, bytes: 16 * 3 * 4)
        let output = try LFM3Buffer(gpu.device, bytes: 16 * 2048 * 2)
        let direct = try LFM3Buffer(gpu.device, bytes: 16 * 2048 * 2)
        let scratch = try LFM3Buffer(gpu.device, bytes: 16 * 16 * 10 * 132 * 4)
        for (prefix, count) in [(1024, 1), (1057, 7), (1151, 16), (1152, 16)] {
            // Each child sees the root and itself, without any siblings.
            let layout: [UInt32] = (0..<count).flatMap { row in
                [0, row == 0 ? 0 : 1, 1 | (UInt32(1) << row)]
            }
            nodes.write(layout)
            let args: [UInt32] = [UInt32(prefix), UInt32(count), 3072, 0]
            let blocks = prefix / 128
            let tiled = args + [UInt32(blocks)]
            try gpu.submit { pass in
                pass.call("attend", [query, kv, query, nodes, direct, scratch],
                          args + [0], groups: 16, rows: count, threads: 256)
                pass.call("attention_blocks", [query, kv, scratch], tiled, groups: 16, rows: blocks)
                pass.call("attend", [query, kv, query, nodes, output, scratch],
                          tiled, groups: 16, rows: count, threads: 256)
            }
            let result = output.read(Float16.self, count: count * 2048)
            let reference = direct.read(Float16.self, count: count * 2048)
            let error = zip(result, reference).map { abs(Float($0) - Float($1)) }
            XCTAssertTrue(error.allSatisfy { $0.isFinite && $0 < 0.002 }, "maximum error \(error.max() ?? 0)")
        }
    }

    func testNonfiniteLogitsDoNotProduceInvalidGatherIndices() throws {
        guard LFM3MetalQ4.supported else { throw XCTSkip("Requires Apple family 10 Metal") }
        let gpu = try LFM3Metal(device: XCTUnwrap(MTLCreateSystemDefaultDevice()))
        let sampler = try LFM3MetalSampling(gpu.device)
        let logits = try LFM3Buffer(gpu.device, bytes: 256 * 16 * 4)
        var raw = [Float](repeating: 0, count: 256 * 16)
        raw.replaceSubrange(256..<512, with: repeatElement(.nan, count: 256))
        logits.write(raw)
        for k in [1, 16] {
            try gpu.submit { sampler.select($0, logits: logits, rows: 1, vocabulary: raw.count, k: k) }
            XCTAssertEqual(sampler.ids.read(UInt32.self, count: k), (256..<(256 + k)).map(UInt32.init))
            XCTAssertThrowsError(try sampler.choices(rows: 1, k: k))
        }
    }

    func testQ4TileMatchesReferenceIncludingPartialRows() throws {
        guard LFM3MetalQ4.supported else { throw XCTSkip("Requires Apple family 10 Metal") }
        let scales = MLXArray((0..<1024).map { Float16($0 % 23 - 11) / 512 }, [64, 16])
        let weight = MLXArray((0..<4096).map { UInt32($0) &* 2654435761 }, [64, 64])
        let reference = LFM3Linear.affine(weight: weight, scales: scales, biases: -8 * scales)
        let metal = LFM3MetalQ4(weight: weight, scales: scales)
        for rows in [1, 2, 5, 8, 15, 16, 17, 32] {
            let x = MLXArray((0..<(rows * 512)).map { Float16(($0 * 17) % 79 - 39) / 128 }, [rows, 512])
            let expected = reference(x)
            for splits in [1, 4, 8, 16] {
                let value = metal.project(x, splits: splits)
                let error = abs(value - expected).max().item(Float.self)
                XCTAssertLessThan(error, 0.005, "\(rows) rows, \(splits) partitions")
            }
        }
    }
}
#endif
