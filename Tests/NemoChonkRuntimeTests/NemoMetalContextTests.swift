#if os(macOS) && arch(arm64)
import Metal
import XCTest
@testable import MereRunNemoChonkModel

final class NemoMetalContextTests: XCTestCase {
    func testWorkspaceBounds() {
        XCTAssertEqual(NemoMetalDecoder.cacheRows(for: 1), 8192)
        XCTAssertEqual(NemoMetalDecoder.cacheRows(for: 8192), 8192)
        XCTAssertEqual(NemoMetalDecoder.cacheRows(for: 32_769), 40_960)
        XCTAssertEqual(NemoMetalDecoder.cacheRows(for: 1_048_576), 1_048_576)
        for span in [2049, 32_768, 32_769, 131_072, 262_144, 524_288, 1_048_575, 1_048_576] {
            let n = NemoMetalIndex.tileRows(span: span)
            let stripes = (span + NemoMetalIndex.stripe - 1) / NemoMetalIndex.stripe
            XCTAssertGreaterThan(n, 0)
            XCTAssertTrue(n.isMultiple(of: 16))
            XCTAssertLessThanOrEqual(n*span, NemoMetalIndex.rankCount)
            XCTAssertLessThanOrEqual(32*n*span, Int(UInt32.max))
            XCTAssertLessThanOrEqual(stripes, 256)
            XCTAssertLessThanOrEqual(n*stripes*256, NemoMetalIndex.histogramCount)
        }
    }

    func testVerifierCrossesHiddenRing() throws {
        let gpu = try NemoMetalTestGPU()
        let width = 3072
        let ring = NemoMetalDecoder.hiddenRows
        var streams = [Float](repeating: 0, count: 9*width)
        for i in 0..<3 { streams[i*3*width+i] = 1 }
        let hidden = try gpu.buffer([Float](repeating: 0, count: (ring+3)*width))
        let scale = try gpu.buffer([UInt16](repeating: 0x3f80, count: width))
        let zeros = try gpu.buffer([UInt16](repeating: 0, count: 3))
        try gpu.run("readWide", [gpu.buffer(streams), zeros, scale, hidden], 256, .hidden, ring-1, 3)
        let x = hidden.contents().assumingMemoryBound(to: Float.self)
        for i in 0..<3 { XCTAssertGreaterThan(x[(ring-1+i)*width+i], 0) }
        let ids = try gpu.buffer([UInt32](repeating: 0, count: ring+3))
        let pair = try gpu.buffer([Float](repeating: 0, count: 6*width))
        try gpu.run("pairInputs", [ids, scale, hidden, scale, scale, pair], 256, .rows, ring-1, 3)
        let y = pair.contents().assumingMemoryBound(to: Float.self)
        for i in 0..<3 { XCTAssertGreaterThan(y[(2*i+1)*width+i], 0) }
    }

    func testTiledSelectionToLastContextPosition() throws {
        let gpu = try NemoMetalTestGPU()
        let names = ["indexScores", "selectKeys", "keyHistogram", "keyThreshold", "keyCounts", "keyOffsets", "keyScatter"]
        var kernels = try Dictionary(uniqueKeysWithValues: names.map { ($0, try gpu.pipeline($0)) })
        let rows = 32
        let span = NemoMetalDecoder.capacity
        func scratch(_ words: Int) throws -> MTLBuffer {
            try XCTUnwrap(gpu.device.makeBuffer(length: words*4, options: .storageModeShared))
        }
        let keys = try scratch(span*64)
        let values = keys.contents().assumingMemoryBound(to: UInt16.self)
        memset(keys.contents(), 0, keys.length)
        // Most keys tie. The last 32 dominate and must be masked per row.
        for i in (span-rows)..<span { values[i*128+127] = 0x4000 }
        let query = try gpu.buffer([Float](repeating: 1, count: rows*512))
        var weights = [Float](repeating: 1, count: rows*4)
        for r in stride(from: 1, to: rows, by: 2) { weights[r*4+3] = -4 }
        let ids = try scratch(rows*2048)
        let bindings = try [query, keys, gpu.buffer(weights), scratch(NemoMetalIndex.rankCount), ids,
                            scratch(NemoMetalIndex.histogramCount), scratch(rows*2), scratch(rows*256)]
        func check(_ n: Int, _ end: Int) throws {
            var op = NemoMetalOperation(pipelines: [kernels["indexScores"]!], buffers: bindings,
                                        threads: 32, input: 0, output: 0, mode: .ranks)
            op.indexer = NemoMetalIndex(kernels)
            memset(ids.contents(), 0xff, ids.length)
            try gpu.encode([op], position: end-n, rows: n)
            let out = ids.contents().assumingMemoryBound(to: UInt32.self)
            for r in 0..<n {
                let hits = r.isMultiple(of: 2) ? max(0, end-n+r+1-(span-rows)) : 0
                let expected = Array(0..<(2048-hits)) + Array((span-rows)..<(span-rows+hits))
                let actual = (0..<2048).map { Int(out[r*2048+$0]) }
                XCTAssertEqual(actual, expected, "row \(r)")
            }
        }
        try check(3, span)
        try check(rows, span)
        // Compare an unaligned multi-stripe batch with the original
        // row selector. Vary both halves of the dot and all four weights.
        let end = 35_013
        for i in 0..<end {
            values[i*128] = UInt16(0x3e00 + i*109%659)
            values[i*128+127] = UInt16(0x3c00 + i*349%1103)
        }
        let q = query.contents().assumingMemoryBound(to: Float.self)
        for h in 0..<(rows*4) { q[h*128] = Float(h%7-3) }
        func compare() throws {
            var op = NemoMetalOperation(pipelines: [kernels["indexScores"]!], buffers: bindings,
                                        threads: 32, input: 0, output: 0, mode: .ranks)
            op.indexer = NemoMetalIndex(kernels)
            try gpu.encode([op], position: end-rows, rows: rows)
            let reference = try scratch(rows*2048)
            try gpu.run("indexScores", Array(bindings.prefix(4)), 32, .ranks, end-rows, rows)
            try gpu.run("selectKeys", [bindings[3], reference], 256, .selection, end-rows, rows)
            XCTAssertEqual(memcmp(reference.contents(), ids.contents(), rows*2048*4), 0)
        }
        try compare()
        if let lib = try NemoMetalPrefill.library(device: gpu.device) {
            for name in ["indexPrompt", "packRows"] { kernels[name] = try gpu.pipeline(name, in: lib) }
            try compare()
            memset(keys.contents(), 0, end*128*2)
            try check(rows, span-1)
            try check(rows, span)
        }
    }
}
#endif
