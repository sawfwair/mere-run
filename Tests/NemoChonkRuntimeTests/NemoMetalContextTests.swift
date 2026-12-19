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
            let stripes = (span + NemoMetalIndex.stripe - 1) / NemoMetalIndex.stripe
            XCTAssertLessThanOrEqual(stripes, 256)
            for capacity in [NemoMetalIndex.rankCount, NemoMetalIndex.fallbackCount] {
                let n = NemoMetalIndex.tileRows(span: span, capacity: capacity)
                XCTAssertGreaterThan(n, 0)
                XCTAssertTrue(n.isMultiple(of: 16))
                XCTAssertLessThanOrEqual(n*span, capacity)
                for rows in [1, 3, 4, n - 1, n] {
                    let grid = NemoMetalIndex.scoreGrid(span: span, rows: rows)
                    XCTAssertLessThanOrEqual(grid.threads, Int(UInt32.max))
                    XCTAssertEqual(grid.tiled, rows >= 4 && span.isMultiple(of: 4))
                }
                XCTAssertLessThanOrEqual(n*stripes*512, NemoMetalIndex.histogramCount(for: capacity))
            }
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

    private func indexKernels(_ gpu: NemoMetalTestGPU) throws -> [String: MTLComputePipelineState] {
        let names = ["indexScores", "indexTile", "selectKeys", "keyHistogram", "keyRefine", "keyThreshold",
                     "keyCounts", "keyOffsets", "keyScatter"]
        return try Dictionary(uniqueKeysWithValues: names.map { ($0, try gpu.pipeline($0)) })
    }

    func testIndexTilesPreserveEveryScoreBitAndMaskFutureKeys() throws {
        let gpu = try NemoMetalTestGPU()
        let kernels = try indexKernels(gpu)
        let rows = 60, capacity = 65_536
        func sample(_ i: Int) -> UInt16 {
            let bits = UInt16(truncatingIfNeeded: i*997 + i/23)
            return (bits & 0x83ff) + 0x3c80
        }
        let q = try gpu.buffer((0..<rows*512).map { Float(bitPattern: UInt32(sample($0)) << 16) })
        let keys = try XCTUnwrap(gpu.device.makeBuffer(length: capacity*128*2, options: .storageModeShared))
        let values = keys.contents().assumingMemoryBound(to: UInt16.self)
        for i in 0..<capacity*128 { values[i] = sample(i*3+1) }
        let weights = try gpu.buffer((0..<rows*4).map { Float($0%11-5)/7 })
        let expected = try gpu.buffer([UInt32](repeating: .max, count: rows*capacity))
        let scores = try gpu.buffer([UInt32](repeating: .max, count: rows*capacity))
        let selected = try gpu.buffer([UInt32](repeating: .max, count: rows*2048))
        let hist = try gpu.buffer([UInt32](repeating: 0, count: rows*(capacity/NemoMetalIndex.stripe)*512))
        let cutoff = try gpu.buffer([UInt32](repeating: 0, count: rows*2))
        let pipeline = kernels["indexScores"]!
        var op = NemoMetalOperation(pipelines: [pipeline], buffers: [q, keys, weights, scores, selected, hist, cutoff],
                                    threads: 32, input: 0, output: 0, mode: .ranks)
        op.indexer = NemoMetalIndex(kernels)
        for (span, n) in [(32_768, 24), (35_013, 4), (capacity, 4), (capacity, 12), (capacity, rows)] {
            memset(expected.contents(), 0xff, expected.length)
            memset(scores.contents(), 0xff, scores.length)
            let ref = NemoMetalOperation(pipelines: [pipeline], buffers: [q, keys, weights, expected],
                                         threads: 32, input: 0, output: span > 32_768 ? 1 : 0, mode: .ranks)
            try gpu.encode([ref, op], position: span-n, rows: n)
            XCTAssertEqual(memcmp(expected.contents(), scores.contents(), scores.length), 0, "span \(span), rows \(n)")
            if span > 32_768 {
                checkSelection(expected, selected, span: span, rows: n)
            }
        }
    }

    // Reassemble the original sortable words independently of the GPU's
    // stripe masks. Exercise both aligned stripes and unaligned row starts.
    private func checkSelection(_ scores: MTLBuffer, _ selected: MTLBuffer, span: Int, rows: Int) {
        let high = scores.contents().assumingMemoryBound(to: UInt16.self)
        let low = high.advanced(by: rows*span)
        let ids = selected.contents().assumingMemoryBound(to: UInt32.self)
        for row in [1, rows-1] {
            let valid = span - rows + row + 1
            let words: [UInt32] = (0..<valid).map { i in
                let offset = row*span + i
                return UInt32(high[offset]) << 16 | UInt32(low[offset])
            }
            let sorted = words.indices.sorted { a, b in
                words[a] == words[b] ? a < b : words[a] > words[b]
            }
            let actual = (0..<2048).map { Int(ids[row*2048+$0]) }
            XCTAssertTrue(actual == sorted.prefix(2048).sorted(), "span \(span), row \(row) of \(rows)")
        }
    }

    func testLowScoreBitsBreakTiesAcrossStripes() throws {
        let gpu = try NemoMetalTestGPU()
        let rows = 16, span = 35_013
        // Each score is ±(1 + (position % 19) * epsilon). All high halves
        // tie. Alternate which low byte decides and reverse the order by sign.
        var keys = [UInt16](repeating: 0, count: ((span+63)/64*64)*128)
        for p in 0..<span {
            keys[p*128] = 0x3f80
            keys[p*128+1] = UInt16(Float(p%19).bitPattern >> 16)
        }
        var query = [Float](repeating: 0, count: rows*512)
        var weights = [Float](repeating: 0, count: rows*4)
        for r in 0..<rows {
            query[r*512] = 1
            query[r*512+129] = 1
            let sign: Float = r.isMultiple(of: 2) ? 1 : -1
            weights[r*4] = sign
            weights[r*4+1] = sign * Float.ulpOfOne * (r%4 < 2 ? 1 : 256)
        }
        func scratch(_ n: Int) throws -> MTLBuffer {
            try XCTUnwrap(gpu.device.makeBuffer(length: n*4, options: .storageModeShared))
        }
        let ids = try scratch(rows*2048)
        let stripes = (span+NemoMetalIndex.stripe-1)/NemoMetalIndex.stripe
        let buffers = try [gpu.buffer(query), gpu.buffer(keys), gpu.buffer(weights), scratch(rows*span), ids,
                           scratch(rows*stripes*512), scratch(rows*2), scratch(rows*256)]
        var kernels = try indexKernels(gpu)
        func check() throws {
            var op = NemoMetalOperation(pipelines: [kernels["indexScores"]!], buffers: buffers,
                                        threads: 32, input: 0, output: 0, mode: .ranks)
            op.indexer = NemoMetalIndex(kernels)
            memset(ids.contents(), 0xff, ids.length)
            try gpu.encode([op], position: span-rows, rows: rows)
            let actual = ids.contents().assumingMemoryBound(to: UInt32.self)
            for r in 0..<rows {
                let top = r.isMultiple(of: 2) ? [18, 17] : [0, 1]
                let hits = top.flatMap { stride(from: $0, to: span-rows+r+1, by: 19) }
                let selected = (0..<2048).map { Int(actual[r*2048+$0]) }
                XCTAssertTrue(selected == hits.prefix(2048).sorted(), "row \(r)")
            }
        }
        try check()
        if let library = try NemoMetalPrefill.library(device: gpu.device) {
            for name in ["indexPrompt", "packRows"] { kernels[name] = try gpu.pipeline(name, in: library) }
            try check()
        }
    }

    func testTiledSelectionToLastContextPosition() throws {
        let gpu = try NemoMetalTestGPU()
        var kernels = try indexKernels(gpu)
        let span = NemoMetalDecoder.capacity
        let rows = NemoMetalIndex.tileRows(span: span) + 16
        func scratch(_ words: Int) throws -> MTLBuffer {
            try XCTUnwrap(gpu.device.makeBuffer(length: words*4, options: .storageModeShared))
        }
        let keys = try scratch(span*64)
        let values = keys.contents().assumingMemoryBound(to: UInt16.self)
        memset(keys.contents(), 0, keys.length)
        // Most keys tie. The last batch dominates and must be masked per row.
        for i in (span-rows)..<span { values[i*128+127] = 0x4000 }
        let query = try gpu.buffer([Float](repeating: 1, count: rows*512))
        var weights = [Float](repeating: 1, count: rows*4)
        for r in stride(from: 1, to: rows, by: 2) { weights[r*4+3] = -4 }
        let ids = try scratch(rows*2048)
        let bindings = try [query, keys, gpu.buffer(weights), scratch(NemoMetalIndex.rankCount), ids,
                            scratch(NemoMetalIndex.histogramCount(for: NemoMetalIndex.rankCount)),
                            scratch(rows*2), scratch(rows*256)]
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
