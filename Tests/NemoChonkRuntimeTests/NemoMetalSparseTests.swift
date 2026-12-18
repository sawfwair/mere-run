#if os(macOS) && arch(arm64)
import Metal
import XCTest
@testable import MereRunNemoChonkModel

final class NemoMetalSparseTests: XCTestCase {
    private struct GPU {
        let device: MTLDevice
        let library: MTLLibrary
        let queue: MTLCommandQueue

        init() throws {
            guard NemoMetalDecoder.supported, let device = MTLCreateSystemDefaultDevice() else {
                throw XCTSkip("Requires Apple9 GPU")
            }
            self.device = device
            library = try device.makeLibrary(source: NemoMetalSource.library, options: nil)
            queue = try XCTUnwrap(device.makeCommandQueue())
        }

        func buffer<T>(_ values: [T]) throws -> MTLBuffer {
            try values.withUnsafeBytes { bytes in
                try XCTUnwrap(device.makeBuffer(bytes: bytes.baseAddress!, length: bytes.count))
            }
        }

        func run(_ name: String, _ inputs: [MTLBuffer], _ threads: Int, _ mode: NemoMetalOperation.Mode,
                 _ position: Int, _ rows: Int) throws {
            let fn = try XCTUnwrap(library.makeFunction(name: name))
            let pipeline = try device.makeComputePipelineState(function: fn)
            let cmd = try XCTUnwrap(queue.makeCommandBuffer())
            let encoder = try XCTUnwrap(cmd.makeComputeCommandEncoder())
            let op = NemoMetalOperation(pipelines: [pipeline], buffers: inputs, threads: threads,
                                        input: 0, output: 0, mode: mode)
            op.encode(encoder, position: position, rows: rows)
            encoder.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
            XCTAssertEqual(cmd.status, .completed)
        }
    }

    func testExactRadixSelectionAndCausality() throws {
        let gpu = try GPU()
        for (position, rows) in [(2047, 2), (2046, 4), (4095, 1), (8190, 2), (NemoMetalDecoder.capacity - 4, 4)] {
            let span = position + rows
            var ranks = [UInt32](repeating: 0, count: rows*span)
            for i in ranks.indices {
                let key = UInt32(truncatingIfNeeded: i &* 2654435761)
                switch i / span {
                case 0: ranks[i] = key
                case 1: ranks[i] = 42
                case 2: ranks[i] = key % 11
                default: ranks[i] = 0xffff0000 | (key & 65535)
                }
            }
            let ids = try gpu.buffer([UInt32](repeating: .max, count: rows*2048))
            try gpu.run("selectKeys", [gpu.buffer(ranks), ids], 256, .selection, position, rows)
            let values = ids.contents().assumingMemoryBound(to: UInt32.self)
            for row in 0..<rows {
                let end = position + row + 1
                if end <= 2048 {
                    XCTAssertEqual(values[row*2048], .max)
                    continue
                }
                let ordered = (0..<end).sorted { i, j in
                    let a = ranks[row*span+i], b = ranks[row*span+j]
                    return a == b ? i < j : a > b
                }
                let actual = (0..<2048).map { Int(values[row*2048+$0]) }
                XCTAssertEqual(actual, ordered.prefix(2048).sorted())
            }
        }
    }

    func testSignedIndexScoresAndCausalMask() throws {
        let gpu = try GPU()
        // Negative head weights must preserve the order -4 < -2 < 0 < 2.
        let q = try gpu.buffer([Float](repeating: 1, count: 2*512))
        var keys = [UInt16](repeating: 0, count: 4*128)
        keys[0] = 0x4000
        keys[128] = 0x3f80
        keys[256] = 0xbf80
        keys[384] = 0x3f80
        let w = try gpu.buffer([Float]([-1, -1, 0, 0, 1, 1, 0, 0]))
        let ranks = try gpu.buffer([UInt32](repeating: .max, count: 8))
        try gpu.run("indexScores", [q, gpu.buffer(keys), w, ranks], 32, .ranks, 2, 2)
        let values = ranks.contents().assumingMemoryBound(to: UInt32.self)
        XCTAssertLessThan(values[0], values[1])
        XCTAssertLessThan(values[1], values[2])
        XCTAssertEqual(values[3], .max)
        XCTAssertEqual(values[2], values[6])
        XCTAssertLessThan(values[6], values[7])
        XCTAssertLessThan(values[7], values[4])
    }

    func testIndexAndAttentionGatherAcrossDenseBoundary() throws {
        let gpu = try GPU()
        let span = 2049
        // The final position dominates after ReLU. Row zero cannot see it.
        var indexKeys = [UInt16](repeating: 0, count: span*128)
        indexKeys[0] = 0xbf80 // -1
        indexKeys[(span-1)*128] = 0x4000 // 2
        let q = try gpu.buffer([Float](repeating: 1, count: 2*512))
        let w = try gpu.buffer([Float](repeating: 1, count: 8))
        let ranks = try gpu.buffer([UInt32](repeating: 0, count: 2*span))
        try gpu.run("indexScores", [q, gpu.buffer(indexKeys), w, ranks], 32, .ranks, 2047, 2)
        let scores = ranks.contents().assumingMemoryBound(to: UInt32.self)
        XCTAssertEqual(scores[2048], 0)
        XCTAssertEqual(scores[span], 0x80000000)
        XCTAssertEqual(scores[2*span-1], Float(8).bitPattern ^ 0x80000000)
        let ids = try gpu.buffer([UInt32](repeating: 0, count: 4096))
        try gpu.run("selectKeys", [ranks, ids], 256, .selection, 2047, 2)
        let selected = ids.contents().assumingMemoryBound(to: UInt32.self)
        XCTAssertEqual(selected[4094], 2046)
        XCTAssertEqual(selected[4095], 2048)
        var values = [UInt16](repeating: 0, count: span*256)
        values[2048*256] = 0x4180 // 16
        let queries = try gpu.buffer([Float](repeating: 1, count: 32*256))
        let kv = try gpu.buffer(values)
        let weights = try gpu.buffer([Float](repeating: 0, count: 32*2048))
        let output = try gpu.buffer([Float](repeating: 0, count: 32*256))
        try gpu.run("score", [queries, kv, weights, ids], 16*32, .scores, 2047, 2)
        try gpu.run("attend", [weights, kv, output, ids], 16*256, .rows, 2047, 2)
        let result = output.contents().assumingMemoryBound(to: Float.self)
        let expected = 16 * exp(Float(1)) / (2047 + exp(Float(1)))
        for h in 0..<16 {
            XCTAssertEqual(result[h*256], 0)
            XCTAssertEqual(result[(16+h)*256], expected, accuracy: 0.00015)
        }
    }
}
#endif
