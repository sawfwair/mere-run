#if os(macOS) && arch(arm64)
import Metal
import XCTest
@testable import MereRunNemoChonkModel

final class NemoMetalPrefillTests: XCTestCase {
    func testProjectionTilesMatchFourRows() throws {
        let gpu = try NemoMetalTestGPU()
        let width = 768
        let values = (0..<4*width).map { Float(($0*19)%97-48) / 101 }
        let input = try gpu.buffer(Array(repeating: values, count: NemoMetalDecoder.prefillRows/4).flatMap { $0 })
        for (name, height, rows) in [("linear", 4, 8), ("linear", 24, 12), ("linear", 72, 20),
                                     ("square", 384, 28), ("router", 512, NemoMetalDecoder.prefillRows)] {
            let weights = try gpu.buffer((0..<width*height).map { UInt16(0x3b00 + $0 % 291) })
            let output = try gpu.buffer([Float](repeating: .nan, count: height*rows))
            let pipelines = try ["1", "2", "3", "4", "Tile"].map { try gpu.pipeline(name + $0) }
            let op = NemoMetalOperation(pipelines: pipelines, buffers: [input, weights, output],
                                        threads: height*32, input: width, output: height, mode: .matrix)
            try gpu.encode([op], rows: 4)
            let expected = Data(bytes: output.contents(), count: 4*height*4)
            memset(output.contents(), 0xff, expected.count)
            try gpu.encode([op], rows: 3)
            XCTAssertEqual(Data(bytes: output.contents(), count: 3*height*4), expected.prefix(3*height*4))
            try gpu.encode([op], rows: rows)
            for offset in stride(from: 0, to: rows*height*4, by: expected.count) {
                XCTAssertEqual(Data(bytes: output.contents().advanced(by: offset), count: expected.count), expected)
            }
        }
    }

    func testConvolutionKeepsHistoryAcrossWideBatchesAndRejection() throws {
        let gpu = try NemoMetalTestGPU()
        let width = 256
        let rows = NemoMetalPrefill.rows
        let input = try gpu.buffer([Float](repeating: 0, count: rows*width))
        let history = try gpu.buffer([Float](repeating: .nan, count: NemoMetalPlan.historyRows*width))
        let output = try gpu.buffer([Float](repeating: 0, count: rows*width))
        let filter = try gpu.buffer([UInt16](repeating: 0x3f80, count: width*4))
        let op = try NemoMetalOperation(pipelines: [gpu.pipeline("conv")], buffers: [input, filter, history, output],
                                        threads: width, input: width, output: 0, mode: .rows)
        var values = [Float]()
        let blocks = Array(stride(from: 64, through: rows, by: 64))
        for n in blocks + [rows, 60, 12, 3, 2, 1, 1] {
            let position = values.count
            for r in 0..<n {
                let x = (n == 2 || n == 3) && r > 0 ? Float(100) : Float((position+r)%7)
                values.append(x)
                input.contents().assumingMemoryBound(to: Float.self)[r*width] = x
            }
            try gpu.encode([op], position: position, rows: n)
            for r in 0..<n {
                let sum = values[...(position+r)].suffix(4).reduce(0, +)
                let y = output.contents().assumingMemoryBound(to: Float.self)[r*width]
                XCTAssertEqual(y, sum/(1+exp(-sum)), accuracy: 0.0001)
            }
            if n == 2 || n == 3 { values.removeLast(n-1) }
        }
    }

    func testGroupedExpertsPreserveSlotsAndProjections() throws {
        let gpu = try NemoMetalTestGPU()
        try checkExperts(gpu, rows: NemoMetalDecoder.prefillRows, prompt: nil)
    }

    func testMatrixExpertsPreserveSlotsAndBothProjections() throws {
        let gpu = try NemoMetalTestGPU()
        try checkExperts(gpu, rows: 128, prompt: promptLibrary(gpu))
    }

    private func checkExperts(_ gpu: NemoMetalTestGPU, rows: Int, prompt: MTLLibrary?) throws {
        let count = rows*10
        // Four rare experts get one, two, three and four slots respectively.
        var ids = (0..<count).map { UInt32($0%10) }
        for i in 0..<4 {
            for r in 0...i { ids[r*10+i] = UInt32(10+i) }
        }
        let slots = try gpu.buffer(ids)
        let jobWords = prompt == nil ? count*6 : (14 + count/32)*34
        let jobs = try gpu.buffer([UInt32](repeating: 0, count: jobWords))
        let dispatch = try gpu.buffer([UInt32](repeating: 0, count: 6))
        var route = try NemoMetalOperation(pipelines: [gpu.pipeline("groupRoutes")],
                                           buffers: [slots, jobs, dispatch], threads: 256, input: 0, output: 0, mode: .routes)
        if let prompt { route.promptPipeline = (try gpu.pipeline("groupPrompt", in: prompt), 256) }
        try gpu.encode([route], rows: rows)
        let pattern = (0..<4096).map { UInt8(truncatingIfNeeded: $0*131 + $0/23) }
        let packed = try gpu.buffer(Array(repeating: pattern, count: 14*768/2).flatMap { $0 })
        let scaleBytes = (0..<14).flatMap { expert in
            let pattern = (0..<32).map { UInt8(110 + expert + $0%3) }
            return Array(repeating: pattern, count: 768*4096/(32*32)).flatMap { $0 }
        }
        let scales = try gpu.buffer(scaleBytes)
        for (width, height) in [(768, 4096), (4096, 768)] {
            let n = (width == 768 ? rows : count)*width
            // Dyadic inputs keep partial sums exactly representable in either reduction order.
            let divisor: Float = prompt == nil ? 101 : 128
            let input = try gpu.buffer((0..<n).map { Float($0%71-31) / divisor })
            let output = try gpu.buffer([Float](repeating: 0, count: height*count))
            var op = try NemoMetalOperation(pipelines: [gpu.pipeline("expert")], buffers: [input, packed, scales, slots, output],
                                             threads: height*10*32, input: width, output: height, mode: .rows)
            try gpu.encode([op], rows: rows)
            let expected = Data(bytes: output.contents(), count: height*count*4)
            memset(output.contents(), 0xff, expected.count)
            op.prefillExpert = (try gpu.pipeline("groupedExpert"), jobs, dispatch)
            if let prompt {
                try checkPackedProjection(gpu, prompt, &op, rows: rows, jobs: jobs, dispatch: dispatch)
            } else {
                try gpu.encode([op], rows: rows)
            }
            XCTAssertEqual(Data(bytes: output.contents(), count: expected.count), expected)
        }
    }

    private func checkPackedProjection(_ gpu: NemoMetalTestGPU, _ library: MTLLibrary,
                                       _ op: inout NemoMetalOperation, rows: Int,
                                       jobs: MTLBuffer, dispatch: MTLBuffer) throws {
        let groups = Int(dispatch.contents().assumingMemoryBound(to: UInt32.self)[1])
        let intermediate = try gpu.buffer([UInt16](repeating: .max, count: groups*32*4096))
        let up = op.input == 768
        let index = up ? 4 : 0
        let original = op.buffers[index]
        op.buffers[index] = intermediate
        op.promptPipeline = (try gpu.pipeline("expertPrompt", in: library), 128)
        if up {
            let gathered = try gpu.buffer([UInt16](repeating: .max, count: groups*32*768))
            op.promptGather = (try gpu.pipeline("gatherPrompt", in: library), gathered)
            try gpu.encode([op], rows: rows)
        }
        // Unpack the first projection for comparison, or pack independently
        // generated inputs for the second. The unused rows stay poisoned.
        let words = jobs.contents().assumingMemoryBound(to: UInt32.self)
        let packed = intermediate.contents().assumingMemoryBound(to: UInt16.self)
        let slots = original.contents().assumingMemoryBound(to: Float.self)
        for group in 0..<groups {
            let job = words.advanced(by: group*34)
            for row in 0..<Int(job[1]) {
                let slot = Int(job[row+2])*4096
                let offset = (group*32+row)*4096
                for i in 0..<4096 {
                    if up { slots[slot+i] = Float(bitPattern: UInt32(packed[offset+i]) << 16) }
                    else { packed[offset+i] = UInt16(slots[slot+i].bitPattern >> 16) }
                }
            }
        }
        if !up { try gpu.encode([op], rows: rows) }
    }

    private func promptLibrary(_ gpu: NemoMetalTestGPU) throws -> MTLLibrary {
        guard let lib = try NemoMetalPrefill.library(device: gpu.device) else {
            throw XCTSkip("Requires Metal 4 matrix operations on Apple10")
        }
        return lib
    }

    func testExpertWorkspaceCoversPackedInputsAndEveryFP32OutputSlot() {
        let direct = NemoMetalDecoder.prefillRows
        for rows in [direct, 128, 512, 2048, NemoMetalPrefill.rows, 8192] {
            let sizes = NemoMetalPlan.expertWorkspace(rows: rows)
            let slots = rows * 10
            XCTAssertGreaterThanOrEqual(sizes.jobs, direct * 10 * 6)
            XCTAssertGreaterThanOrEqual(sizes.up, direct * 10 * 4096)
            XCTAssertGreaterThanOrEqual(sizes.down, slots * 768)
            if rows > direct {
                let padded = (512 + slots/32) * 32
                XCTAssertGreaterThanOrEqual(sizes.jobs, (padded/32) * 34)
                XCTAssertGreaterThanOrEqual(2 * sizes.up, padded * 4096)
                XCTAssertGreaterThanOrEqual(2 * sizes.down, padded * 768)
            }
        }
    }

    func testMatrixDownProjectionScattersToLastRouteOfFullPrompt() throws {
        let gpu = try NemoMetalTestGPU()
        let library = try promptLibrary(gpu)
        let rows = NemoMetalPrefill.rows
        let count = rows * 10
        let size = NemoMetalPlan.expertWorkspace(rows: rows).down
        // One active matrix job with one slot at the far end of the output.
        let jobs = try gpu.buffer([UInt32(0), 1, UInt32(count - 1)] + Array(repeating: 0, count: 31))
        let dispatch = try gpu.buffer([UInt32(64), 1, 1, 12, 1, 1])
        let input = try gpu.buffer([UInt16](repeating: 0x3f80, count: 32 * 4096))
        let weights = try gpu.buffer([UInt8](repeating: 0x22, count: 768 * 4096 / 2))
        let scales = try gpu.buffer([UInt8](repeating: 127, count: 768 * 4096 / 32))
        let output = try XCTUnwrap(gpu.device.makeBuffer(length: size * 4, options: .storageModeShared))
        guard output.length >= count * 768 * 4 else { return XCTFail("Missing FP32 route storage") }
        let values = output.contents().assumingMemoryBound(to: Float.self)
        values[(count - 1) * 768 - 1] = -1
        var op = try NemoMetalOperation(pipelines: [gpu.pipeline("expert")],
                                        buffers: [input, weights, scales, jobs, output],
                                        threads: 768 * 10 * 32, input: 4096, output: 768, mode: .rows)
        op.prefillExpert = (try gpu.pipeline("groupedExpert"), jobs, dispatch)
        op.promptPipeline = (try gpu.pipeline("expertPrompt", in: library), 128)
        try gpu.encode([op], rows: rows)
        XCTAssertEqual(values[(count - 1) * 768 - 1], -1)
        for i in (count - 1) * 768..<count * 768 { XCTAssertEqual(values[i], 4096) }
    }

    func testFullPromptBucketsAllExpertsAndSplitsHotRoutes() throws {
        let gpu = try NemoMetalTestGPU()
        let lib = try promptLibrary(gpu)
        let rows = NemoMetalPrefill.rows
        // One hot expert in every row, with the other nine spread over all remaining experts.
        var ids = [UInt32]()
        for row in 0..<rows {
            ids.append(0)
            for slot in 0..<9 {
                let index = row * 9 + slot
                ids.append(UInt32(1 + index % 511))
            }
        }
        let sizes = NemoMetalPlan.expertWorkspace(rows: rows)
        let jobs = try gpu.buffer([UInt32](repeating: .max, count: sizes.jobs))
        let dispatch = try gpu.buffer([UInt32](repeating: 0, count: 6))
        var route = try NemoMetalOperation(pipelines: [gpu.pipeline("groupRoutes")],
                                            buffers: [gpu.buffer(ids), jobs, dispatch],
                                            threads: 256, input: 0, output: 0, mode: .routes)
        route.promptPipeline = (try gpu.pipeline("groupPrompt", in: lib), 256)
        try gpu.encode([route], rows: rows)
        let counts = Dictionary(grouping: ids, by: { $0 }).values.map(\.count)
        let groups = UInt32(counts.reduce(0) { $0 + ($1 + 31)/32 })
        XCTAssertLessThanOrEqual(Int(groups)*32*4096, 2 * sizes.up)
        XCTAssertLessThanOrEqual(Int(groups)*32*768, 2 * sizes.down)
        XCTAssertLessThanOrEqual(ids.count * 768, sizes.down)
        let grid = UnsafeBufferPointer(start: dispatch.contents().assumingMemoryBound(to: UInt32.self), count: 6)
        XCTAssertEqual(Array(grid), [64, groups, 1, 12, groups, 1])
        let words = jobs.contents().assumingMemoryBound(to: UInt32.self)
        var seen = Set<Int>()
        for j in 0..<Int(groups) {
            let job = words.advanced(by: j*34)
            let count = try XCTUnwrap((1...32).contains(job[1]) ? Int(job[1]) : nil)
            for i in 0..<count {
                let slot = Int(job[i+2])
                XCTAssertTrue(ids.indices.contains(slot) && ids[slot] == job[0])
                XCTAssertTrue(seen.insert(slot).inserted)
            }
        }
        XCTAssertEqual(seen.count, ids.count)
    }

    func testPromptMatricesAndSquareMatchDirectProjections() throws {
        let gpu = try NemoMetalTestGPU()
        let lib = try promptLibrary(gpu)
        let rows = 192, width = 768, height = 256
        let input = try gpu.buffer((0..<rows*width).map { Float($0%25-12)/16 })
        let packed = try gpu.buffer([UInt16](repeating: 0, count: rows*width))
        let weights = try gpu.buffer((0..<width*height).map { UInt16(0x3c00 + $0%117) })
        let output = try gpu.buffer([Float](repeating: 0, count: rows*height))
        for name in ["linear", "square"] {
            let pipelines = try ["1", "2", "3", "4", "Tile"].map { try gpu.pipeline(name + $0) }
            var op = NemoMetalOperation(pipelines: pipelines, buffers: [input, weights, output],
                                        threads: height*32, input: width, output: height, mode: .matrix)
            try gpu.encode([op], rows: rows)
            let expected = Data(bytes: output.contents(), count: rows*height*4)
            memset(output.contents(), 0xff, expected.count)
            op.promptMatrix = (try gpu.pipeline("packRows", in: lib), try gpu.pipeline("densePrompt", in: lib),
                               packed, name == "square")
            try gpu.encode([op], rows: rows)
            XCTAssertEqual(Data(bytes: output.contents(), count: expected.count), expected)
        }
    }

    func testPromptHeadSharingMatchesDenseAndSelectedAttention() throws {
        let gpu = try NemoMetalTestGPU()
        let lib = try promptLibrary(gpu)
        let rows = 128, size = rows*16*256
        // Vary the exponent and sign so changing the dot product's
        // reduction order is visible before softmax rounds to BF16.
        func sample(_ i: Int) -> UInt16 {
            let bits = UInt16(truncatingIfNeeded: i*997 + i/23)
            return (bits & 0x83ff) + 0x3c80
        }
        let q = try gpu.buffer((0..<size).map { Float(bitPattern: UInt32(sample($0)) << 16) })
        let kv = try gpu.buffer((0..<(2048+rows)*256).map { sample($0*3+1) })
        let ids = try gpu.buffer((0..<rows*2048).map { UInt32($0%2048 + $0/2048) })
        let scores = try gpu.buffer([Float](repeating: 0, count: rows*16*2048))
        let output = try gpu.buffer([Float](repeating: 0, count: size))
        for position in [0, 3, 1920, 1921, 2047, 2048] {
            var score = try NemoMetalOperation(pipelines: [gpu.pipeline("score")], buffers: [q, kv, scores, ids],
                                               threads: 16*32, input: 0, output: 0, mode: .scores)
            var attend = try NemoMetalOperation(pipelines: [gpu.pipeline("attend")], buffers: [scores, kv, output, ids],
                                                threads: 16*256, input: 0, output: 0, mode: .rows)
            try gpu.encode([score, attend], position: position, rows: rows)
            let expected = Data(bytes: output.contents(), count: size*4)
            let reference = Data(bytes: scores.contents(), count: scores.length)
            memset(output.contents(), 0xff, expected.count)
            memset(scores.contents(), 0xff, rows*16*2048*4)
            score.promptPipeline = (try gpu.pipeline("scorePrompt", in: lib), NemoMetalPrefill.scoreThreads)
            attend.promptPipeline = (try gpu.pipeline("attendPrompt", in: lib), 4*256)
            try gpu.encode([score, attend], position: position, rows: rows)
            reference.withUnsafeBytes { bytes in
                for h in 0..<(rows*16) {
                    let offset = h*2048*4, count = min(position+h/16+1, 2048)*4
                    XCTAssertEqual(memcmp(bytes.baseAddress!+offset, scores.contents()+offset, count), 0)
                }
            }
            XCTAssertEqual(Data(bytes: output.contents(), count: expected.count), expected)
        }
    }

    func testLargerPromptBlocksPreserveTheSIMDTail() {
        let maximum = NemoMetalPrefill.rows
        XCTAssertEqual(NemoMetalDecoder.block(2048, maximum: maximum), 2048)
        for count in 1...(2*maximum) {
            // The previous 512-row schedule used matrices for full blocks
            // and for a final partial block of at least 128 rows.
            let tail = count % 512
            let expected = count - (tail < 128 ? tail : tail % 64)
            var wide = 0
            while wide < count {
                let n = NemoMetalDecoder.block(count - wide, maximum: maximum)
                if n < 128 { break }
                XCTAssertLessThanOrEqual(wide % maximum + n, maximum)
                wide += n
            }
            XCTAssertEqual(wide, expected, "prompt length \(count)")
        }
    }

    func testDraftPairsKeepTheSameMatrixAndSIMDPathsAfterSplitting() {
        func matrixRows(_ total: Int, start: Int, maximum: Int) -> Int {
            var position = start, rows = 0
            while position < total {
                let count = min(total - position, maximum - position % maximum)
                let end = position + NemoMetalDecoder.block(count, maximum: maximum)
                let paired = min(end, total - 1)
                var i = position
                while i < paired {
                    let n = NemoMetalDecoder.block(paired - i, maximum: maximum)
                    if n >= 128 { rows += n }
                    i += n
                }
                position = end
            }
            return rows
        }
        let size = NemoMetalPrefill.rows
        for n in 1...size {
            let expected = matrixRows(n, start: 0, maximum: 512)
            XCTAssertEqual(matrixRows(n, start: 0, maximum: size), expected, "draft length \(n-1)")
            for start in stride(from: 512, to: n, by: 512) {
                XCTAssertEqual(start + matrixRows(n, start: start, maximum: size), expected, "resume \(start) of \(n)")
            }
        }
    }

    func testPrefillCoversPromptWithoutPaddingOrHistoryOverlap() {
        for maximum in [NemoMetalDecoder.prefillRows, NemoMetalPrefill.rows] {
            // Beyond two batches only the final partial batch changes.
            let full = NemoMetalDecoder.capacity
            for remaining in Array(1...2*maximum) + Array((full-maximum)...full) {
                let block = NemoMetalDecoder.block(remaining, maximum: maximum)
                XCTAssertTrue((1...min(remaining, maximum)).contains(block))
                XCTAssertTrue(block <= 2 || block.isMultiple(of: block <= 64 ? 4 : 64))
                let ring = NemoMetalPlan.historyRows
                for r in max(0, block-4)..<block { XCTAssertLessThan(r % ring, ring-3) }
            }
        }
    }
}
#endif
