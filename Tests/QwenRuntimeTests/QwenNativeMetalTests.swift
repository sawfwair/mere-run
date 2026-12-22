#if os(macOS) && arch(arm64)
import CryptoKit
import Metal
import XCTest
@testable import MereRunQwenModel

final class QwenNativeMetalTests: XCTestCase {
    private func run(_ name: String, _ count: Int, _ inputs: [MTLBuffer], _ shape: SIMD4<UInt32> = .zero,
                     position: UInt32 = 0, rows: Int = 1) throws {
        let gpu = inputs[0].device
        let kernels = try QwenMetalKernels(device: gpu, enableDraft: name.hasPrefix("draft"))
        let op = try kernels.operation(name, count, inputs, shape)
        let queue = try XCTUnwrap(gpu.makeCommandQueue())
        let cmd = try XCTUnwrap(queue.makeCommandBuffer())
        let encoder = try XCTUnwrap(cmd.makeComputeCommandEncoder())
        var step = SIMD2(position, UInt32(rows))
        encoder.setBytes(&step, length: 8, index: 12)
        op.encode(encoder, rows: rows)
        encoder.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        XCTAssertEqual(cmd.status, .completed, String(describing: cmd.error))
    }

    private func storage<T>(_ values: [T]) throws -> MTLBuffer {
        guard let gpu = MTLCreateSystemDefaultDevice() else { throw XCTSkip("No GPU") }
        return try values.withUnsafeBytes { raw in
            let pointer = try XCTUnwrap(raw.baseAddress)
            return try XCTUnwrap(gpu.makeBuffer(bytes: pointer, length: raw.count, options: .storageModeShared))
        }
    }

    func testAffineAgainstUnpackedRowsIncludingRoutedExperts() throws {
        let x: [Float] = (0..<128).map { (i: Int) -> Float in Float((i * 5) % 9) - 4 }
        let indices: [UInt32] = [1, 0]
        let scales = try storage([UInt16](repeating: 0x3e80, count: 8))
        let biases = try storage([UInt16](repeating: 0xbf80, count: 8))
        for bits in [4, 8] {
            let stride = 32 / bits
            let mask = 1 << bits
            let codes: [UInt32] = (0..<512).map { (i: Int) -> UInt32 in UInt32((i * 7 + i / 128) % mask) }
            var packed = [UInt32](repeating: 0, count: codes.count/stride)
            for i in codes.indices { packed[i/stride] |= codes[i] << ((i%stride)*bits) }
            let out = try storage([Float](repeating: 0, count: 4))
            let buffers = try [storage(packed), scales, biases, storage(x), out, storage(indices)]
            try run("affine", 128, buffers, SIMD4(128, 2, UInt32(bits), 1))
            let actual = out.contents().assumingMemoryBound(to: Float.self)
            for row in 0..<4 {
                let base = (row ^ 2)*128
                var reference: Float = 0
                for j in x.indices { reference += (Float(codes[base+j])*0.25-1)*x[j] }
                XCTAssertEqual(actual[row], QwenMetalNGrams.rounded(reference))
            }
        }
    }

    func testStableSelectionAndNormalizedWeights() throws {
        var logits = [Float](repeating: 0, count: 256)
        for i in [250, 249, 65, 35, 4, 3, 2, 1, 0] { logits[i] = 4 }
        let ids = try storage([UInt32](repeating: 0, count: 8))
        let scores = try storage([Float](repeating: 0, count: 8))
        try run("selectEight", 32, [storage(logits), ids, scores])
        let indices = ids.contents().assumingMemoryBound(to: UInt32.self)
        let probabilities = scores.contents().assumingMemoryBound(to: Float.self)
        XCTAssertEqual((0..<8).map { indices[$0] }, [0, 1, 2, 3, 4, 35, 65, 249])
        for i in 0..<8 { XCTAssertEqual(probabilities[i], 0.125, accuracy: 1e-6) }
        try run("bestToken", 256, [storage(logits), ids], SIMD4(256, 0, 0, 0))
        XCTAssertEqual(indices[0], 0)
    }

    func testDeltaResetIgnoresOldState() throws {
        var inputs = [Float](repeating: 0, count: 8192)
        inputs[0] = 1
        inputs[2048] = 1
        inputs[4096] = 4
        let state = try storage([Float](repeating: 2, count: 9*4096*128))
        let output = try storage([Float](repeating: 0, count: 4096))
        let args = try [storage(inputs), storage([Float](repeating: 0.5, count: 64)), state, output]
        for (position, expected) in [(0, Float(2)), (1, 2.5), (0, 2)] {
            try run("deltaStep", 4096*32, args, position: UInt32(position))
            XCTAssertEqual(output.contents().load(as: Float.self), expected)
        }
    }

    func testDenseAttentionAtFinalPositionAndReset() throws {
        let query = try storage([Float](repeating: 0, count: 4096))
        let gates = try storage([Float](repeating: 0, count: 8192))
        let cache = try storage([UInt16](repeating: 0x4000, count: 2048*1024))
        let out = try storage([Float](repeating: 0, count: 4096))
        let values = cache.contents().assumingMemoryBound(to: UInt16.self)
        for i in 512..<1024 { values[i] = 0x4080 }
        try run("attend", 4096, [query, cache, gates, out], position: 2047)
        XCTAssertEqual(out.contents().load(as: Float.self), 1)
        try run("attend", 4096, [query, cache, gates, out])
        XCTAssertEqual(out.contents().load(as: Float.self), 2)
    }

    func testDraftProjectionReadsBF16AndWritesOnlyLiveRows() throws {
        // One nonzero entry per output, including both ends of each reduction tile.
        var w = [UInt16](repeating: 0, count: 16*128)
        for i in 0..<16 { w[i*128 + i*8 + i%8] = 0x3f00 }
        let weights = try storage(w)
        let inputValues: [Float] = (0..<(8 * 128)).map { (i: Int) -> Float in Float(i / 128 + i % 128) }
        let input = try storage(inputValues)
        for rows in [1, 3, 8] {
            let result = try storage([Float](repeating: -1, count: 16*8))
            try run("draftMatrix", 16*32, [weights, input, result], SIMD4(128, 16, 0, 0), rows: rows)
            let actual = result.contents().assumingMemoryBound(to: Float.self)
            for row in 0..<8 {
                for i in 0..<16 {
                    let expected = Float(row + i*8 + i%8) * 0.5
                    XCTAssertEqual(actual[row*16+i], row < rows ? expected : -1)
                }
            }
        }
    }

    func testDraftAttentionIgnoresRejectedFutureValues() throws {
        let query = try storage([Float](repeating: 0, count: 2048*8))
        var cache = [Float](repeating: 0, count: 512*8)
        for i in 0..<8 {
            cache[512*i+256] = i < 4 ? Float(2*i+1) : 1024
        }
        let result = try storage([Float](repeating: -1, count: 2048*8))
        try run("draftAttention", 16*256, [query, storage(cache), result], position: 2, rows: 2)
        let actual = result.contents().assumingMemoryBound(to: Float.self)
        XCTAssertEqual(actual[0], 4)
        XCTAssertEqual(actual[2048], 4)
        XCTAssertEqual(actual[4096], -1)
    }

    func testProjectionUsesFourInjectionSlotsInEveryInputRecord() throws {
        var values = [Float](repeating: -100, count: 260*8)
        for row in 0..<8 {
            for col in 0..<256 { values[row*260+col] = Float(row+1) }
        }
        let x = try storage(values)
        let output = try storage([Float](repeating: 0, count: 8*4))
        let routes = try storage([UInt32](repeating: 0, count: 64))
        let scales = try storage([UInt16](repeating: 0x3e80, count: 16))
        let biases = try storage([UInt16](repeating: 0xbf80, count: 16))
        for bits in [4, 8] {
            let code: UInt32 = bits == 4 ? 0x88888888 : 0x08080808
            let weights = try storage([UInt32](repeating: code, count: 4*256*bits/32))
            for rows in 1...8 {
                try run("affine", 128, [weights, scales, biases, x, output, routes],
                        SIMD4(256, 4, UInt32(bits), 0), rows: rows)
                for i in 0..<(rows*4) {
                    XCTAssertEqual(output.contents().load(fromByteOffset: i*4, as: Float.self), Float(i/4+1)*256)
                }
            }
        }
    }

    func testRejectionRestoresEachDeltaPrefixAcrossRingWrap() throws {
        var inputs = [Float](repeating: 0, count: 8*8192)
        for row in 0..<8 {
            inputs[row*8192] = 1
            inputs[row*8192+2048] = 1
            inputs[row*8192+4096] = Float(2*(row+1))
        }
        let state = try storage([Float](repeating: 0, count: 9*4096*128))
        let output = try storage([Float](repeating: 0, count: 8*4096))
        let rates: [Float] = (0..<(8 * 64)).map { (i: Int) -> Float in i % 2 == 0 ? 1 : 0.5 }
        let args = try [storage(inputs), storage(rates), state, output]
        for accepted in 1...8 {
            try run("deltaStep", 4096*32, args, rows: 8)
            try run("deltaStep", 4096*32, args, position: 8, rows: 8)
            var expected: Float = 0
            for count in [8, accepted] {
                for i in 1...count { expected = (expected + Float(2*i))*0.5 }
            }
            try run("deltaStep", 4096*32, args, position: UInt32(8+accepted))
            XCTAssertEqual(output.contents().load(as: Float.self), (expected+2)*0.5, accuracy: 0.06)
        }
    }

    func testDraftStopsAtFirstMismatchAndNeverAcceptsLaterCoincidences() {
        let proposed = [3, 4, 5, 6, 7, 8, 9]
        for index in 0...proposed.count {
            var verified = proposed.map(UInt32.init) + [10]
            verified[index] = 20
            verified.withUnsafeBufferPointer {
                XCTAssertEqual(QwenMetalDecoder.acceptedPrefix(proposed, predictions: $0), index)
            }
        }
        for confidence in [Float(0), 1] {
            let scores = [Float](repeating: confidence, count: 7)
            let depth = scores.withUnsafeBufferPointer(QwenMetalDecoder.verificationDepth)
            XCTAssertEqual(depth, confidence == 0 ? 0 : 7)
        }
    }

    func testExpertProjectionsKeepEachPositionsRouteOrder() throws {
        // Shift the ranking each time so the second occurrence of each
        // expert consumes a different slot. The third occurrence runs alone.
        let ids: [UInt32] = (0..<24).map { (i: Int) -> UInt32 in UInt32((i + i / 8) % 8) }
        let routes = try storage(ids)
        let links = try storage([UInt32](repeating: 0, count: 48))
        try run("linkRoutes", 64, [routes, links], rows: 3)
        var codes = [UInt32]()
        for id in 1...8 {
            let word = UInt32(id) * 0x11111111
            codes.append(contentsOf: repeatElement(word, count: 2048*512/8))
        }
        let weights = try storage(codes)
        let scales = try storage([UInt16](repeating: 0x3f80, count: 8*2048*512/64))
        let biases = try storage([UInt16](repeating: 0, count: 8*2048*512/64))
        for up in [true, false] {
            let width = up ? 2048 : 512
            let height = up ? 512 : 2048
            let size = (up ? 3 : 24)*width
            let inputValues: [Float] = (0..<size).map { (i: Int) -> Float in Float(i / width + 1) }
            let input = try storage(inputValues)
            let output = try storage([Float](repeating: -1, count: 24*height))
            try run(up ? "routeUp" : "routeDown", 8*height*32,
                    [weights, scales, biases, input, output, routes, links], rows: 3)
            let values = output.contents().assumingMemoryBound(to: Float.self)
            for slot in ids.indices {
                let x = up ? slot/8+1 : slot+1
                let expected = Float(x * width * (Int(ids[slot])+1))
                XCTAssertEqual(values[slot*height], expected)
                XCTAssertEqual(values[(slot+1)*height-1], expected)
            }
        }
    }

    func testSharedExpertPairingUsesAtMostTwoOccurrencesPerLeader() throws {
        let routeIDs: [UInt32] = (0..<64).map { (i: Int) -> UInt32 in UInt32(i % 8) }
        let routes = try storage(routeIDs)
        let links = try storage([UInt32](repeating: 0, count: 128))
        try run("linkRoutes", 64, [routes, links], rows: 7)
        let pairs = links.contents().assumingMemoryBound(to: UInt32.self)
        for i in 0..<56 {
            XCTAssertEqual(pairs[2*i], UInt32((i/8)%2))
            XCTAssertEqual(pairs[2*i+1], UInt32(min(56, i+8)))
        }
    }

    private func toBF16(_ value: Float) -> UInt16 {
        let bits = value.bitPattern
        return UInt16((bits &+ 32767 &+ ((bits >> 16) & 1)) >> 16)
    }

    private func fromBF16(_ bits: UInt16) -> Float {
        Float(bitPattern: UInt32(bits) << 16)
    }

    func testSelectAndGroupWithIndirectRouteGateUpAndRouteDown16() throws {
        // 4 tokens: expert 0 appears 4 times, expert 1 appears 3 times, expert 2 twice, experts 3..25 once.
        var logits = [Float](repeating: -10, count: 4 * 256)
        let chosen: [[Int]] = [
            [0, 1, 2, 3, 4, 5, 6, 7],
            [0, 1, 2, 8, 9, 10, 11, 12],
            [0, 1, 13, 14, 15, 16, 17, 18],
            [0, 19, 20, 21, 22, 23, 24, 25],
        ]
        for (row, experts) in chosen.enumerated() {
            for (rank, e) in experts.enumerated() {
                logits[row * 256 + e] = Float(20 - rank)
            }
        }
        let logitsBuf = try storage(logits)
        let routesBuf = try storage([UInt32](repeating: 0, count: 64))
        let scoresBuf = try storage([Float](repeating: 0, count: 64))
        let groupsBuf = try storage([UInt32](repeating: 0, count: 2560))
        let argsBuf = try storage([UInt32](repeating: 0, count: 8))
        try run("selectAndGroup", 256, [logitsBuf, routesBuf, scoresBuf, groupsBuf, argsBuf], rows: 4)
        let args = argsBuf.contents().assumingMemoryBound(to: UInt32.self)
        XCTAssertEqual(args[0], 64)
        XCTAssertEqual(args[1], 26)
        XCTAssertEqual(args[4], 128)
        XCTAssertEqual(args[5], 26)

        // Verify indirect routeGateUp + routeDown16 produce identical values across multiplicities 1..4.
        let numExperts = 26
        var gCodes = [UInt32](repeating: 0x11111111, count: numExperts * 512 * 256)
        var uCodes = [UInt32](repeating: 0x11111111, count: numExperts * 512 * 256)
        for e in 0..<numExperts {
            let word = UInt32((e % 4) + 1) * 0x11111111
            let base = e * 512 * 256
            for i in 0..<(512 * 256) {
                gCodes[base + i] = word
                uCodes[base + i] = 0x11111111
            }
        }
        let bfQuarter = toBF16(0.0009765625) // 1 / 1024
        let bfZero = toBF16(0)
        let gScale = try storage([UInt16](repeating: bfQuarter, count: numExperts * 512 * 32))
        let gBias = try storage([UInt16](repeating: bfZero, count: numExperts * 512 * 32))
        let uScale = try storage([UInt16](repeating: bfQuarter, count: numExperts * 512 * 32))
        let uBias = try storage([UInt16](repeating: bfZero, count: numExperts * 512 * 32))
        var mixedBF = [UInt16](repeating: 0, count: 4 * 2048)
        for r in 0..<4 {
            let v = toBF16(Float(r + 1))
            for c in 0..<2048 { mixedBF[r * 2048 + c] = v }
        }
        let mixedBuf = try storage(mixedBF)
        let gateOut = try storage([UInt16](repeating: 0, count: 32 * 512))
        let dCodes = try storage([UInt32](repeating: 0x11111111, count: numExperts * 2048 * 64))
        let dScale = try storage([UInt16](repeating: toBF16(1.0 / 512.0), count: numExperts * 2048 * 8))
        let dBias = try storage([UInt16](repeating: bfZero, count: numExperts * 2048 * 8))
        let routedOut = try storage([Float](repeating: -1, count: 32 * 2048))

        let gpu = mixedBuf.device
        let kernels = try QwenMetalKernels(device: gpu)
        let queue = try XCTUnwrap(gpu.makeCommandQueue())
        let cmd = try XCTUnwrap(queue.makeCommandBuffer())
        let enc = try XCTUnwrap(cmd.makeComputeCommandEncoder())
        var step = SIMD2<UInt32>(0, 4)
        enc.setBytes(&step, length: 8, index: 12)
        var upOp = try kernels.operation("routeGateUp", 256,
                                         [try storage(gCodes), gScale, gBias, try storage(uCodes), uScale, uBias,
                                          mixedBuf, gateOut, groupsBuf])
        upOp.indirect = argsBuf
        upOp.indirectOffset = 0
        upOp.encode(enc, rows: 4)
        var downOp = try kernels.operation("routeDown16", 256, [dCodes, dScale, dBias, gateOut, routedOut, groupsBuf])
        downOp.indirect = argsBuf
        downOp.indirectOffset = 16
        downOp.encode(enc, rows: 4)
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        XCTAssertEqual(cmd.status, .completed)

        let gatePtr = gateOut.contents().assumingMemoryBound(to: UInt16.self)
        let routedPtr = routedOut.contents().assumingMemoryBound(to: Float.self)
        for (row, experts) in chosen.enumerated() {
            for (rank, e) in experts.enumerated() {
                let slot = row * 8 + rank
                let xVal = Float(row + 1)
                let gVal = QwenMetalNGrams.rounded(Float((e % 4) + 1) * xVal * 2.0)
                let uVal = QwenMetalNGrams.rounded(xVal * 2.0)
                let siluG = QwenMetalNGrams.rounded(gVal / (1.0 + exp(-gVal)))
                let expectedGate = QwenMetalNGrams.rounded(siluG * uVal)
                XCTAssertEqual(fromBF16(gatePtr[slot * 512]), expectedGate, accuracy: 1e-2)
                XCTAssertEqual(routedPtr[slot * 2048], expectedGate, accuracy: 2e-2)
            }
        }
    }

    func testLmHeadArgmaxMatchesReferenceAcrossWidths() throws {
        // 64 rows (2 blocks of 32), cols=2048 Q4; pick distinct winning row per token, with tie on token 3.
        let rows = 64
        var packed = [UInt32](repeating: 0x11111111, count: rows * 256)
        var scales = [UInt16](repeating: toBF16(0.0009765625), count: rows * 32)
        let biases = [UInt16](repeating: toBF16(0), count: rows * 32)
        // Make row 7 highest for all positive x, row 39 tied with row 7 -> row 7 must win tie-break.
        for j in 0..<256 {
            packed[7 * 256 + j] = 0x55555555
            packed[39 * 256 + j] = 0x55555555
        }
        scales[7 * 32] = toBF16(0.0009765625)
        let xBuf = try storage([UInt16](repeating: toBF16(1.0), count: 4 * 2048))
        let pVals = try storage([Float](repeating: -Float.infinity, count: 4 * 4))
        let pIdxs = try storage([UInt32](repeating: UInt32.max, count: 4 * 4))
        let pred = try storage([UInt32](repeating: 999, count: 4))
        let gpu = xBuf.device
        let kernels = try QwenMetalKernels(device: gpu)
        let queue = try XCTUnwrap(gpu.makeCommandQueue())
        let cmd = try XCTUnwrap(queue.makeCommandBuffer())
        let enc = try XCTUnwrap(cmd.makeComputeCommandEncoder())
        var headOp = try kernels.operation("lmHeadArgmax4", (rows / 16) * 256,
                                           [try storage(packed), try storage(scales), try storage(biases),
                                            xBuf, pVals, pIdxs],
                                           SIMD4(2048, UInt32(rows), 4, 0))
        headOp.serial = true
        headOp.encode(enc, rows: 4)
        let redOp = try kernels.operation("bestTokenReduce", 256, [pVals, pIdxs, pred], SIMD4(UInt32(rows / 16), 0, 0, 0))
        redOp.encode(enc, rows: 4)
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        XCTAssertEqual(cmd.status, .completed)
        let winners = pred.contents().assumingMemoryBound(to: UInt32.self)
        for r in 0..<4 { XCTAssertEqual(winners[r], 7) }
    }

    func testHcUpMixSupportsQ4AndQ8InterleavedWeights() throws {
        // 2048 channels x 4 streams x 256 cols -> interleaved [2048*4, 256].
        let interleavedRows = 2048 * 4
        var low = [UInt16](repeating: 0, count: 2 * 260)
        for r in 0..<2 {
            let v = toBF16(Float(r + 1))
            for c in 0..<256 { low[r * 260 + c] = v }
        }
        var hcNormal = [UInt16](repeating: 0, count: 2 * 8192)
        for r in 0..<2 {
            for s in 0..<4 {
                let v = toBF16(Float(s + 1))
                for i in 0..<2048 { hcNormal[r * 8192 + s * 2048 + i] = v }
            }
        }
        let lowBuf = try storage(low)
        let hcBuf = try storage(hcNormal)
        let scales = try storage([UInt16](repeating: toBF16(1.0 / 256.0), count: interleavedRows * 4))
        let biases = try storage([UInt16](repeating: toBF16(0), count: interleavedRows * 4))
        for bits in [4, 8] {
            let word: UInt32 = bits == 4 ? 0x11111111 : 0x01010101
            let packed = try storage([UInt32](repeating: word, count: interleavedRows * (256 * bits / 32)))
            let mixed = try storage([UInt16](repeating: 0, count: 2 * 2048))
            try run("hcUpMix2", 2048 * 16, [packed, scales, biases, lowBuf, hcBuf, mixed],
                    SIMD4(256, 8192, UInt32(bits), 0), rows: 2)
            let outPtr = mixed.contents().assumingMemoryBound(to: UInt16.self)
            for r in 0..<2 {
                // gate = 256 * (r+1) * (1/256) = r+1; sigmoid(r+1) * (1+2+3+4) * 0.25
                let gateVal = QwenMetalNGrams.rounded(Float(r + 1))
                let sig = QwenMetalNGrams.rounded(1.0 / (1.0 + exp(-gateVal)))
                var acc: Float = 0
                for s in 1...4 { acc += QwenMetalNGrams.rounded(Float(s) * sig) }
                let expected = QwenMetalNGrams.rounded(acc * 0.25)
                XCTAssertEqual(fromBF16(outPtr[r * 2048]), expected, accuracy: 2e-2)
                XCTAssertEqual(fromBF16(outPtr[r * 2048 + 2047]), expected, accuracy: 2e-2)
            }
        }
    }

    func testFusedRouterSharedGateUpAndSelectSharedDown() throws {
        let rows = 2
        let mixed = try storage([UInt16](repeating: toBF16(1.0), count: rows * 2048))
        var routerW = [UInt16](repeating: toBF16(0), count: 256 * 2048)
        for e in 0..<8 {
            let w = toBF16(Float(10 - e) / 2048.0)
            for c in 0..<2048 { routerW[e * 2048 + c] = w }
        }
        let gCodes = try storage([UInt32](repeating: 0x11111111, count: 512 * 256))
        let gScale = try storage([UInt16](repeating: toBF16(1.0 / 2048.0), count: 512 * 32))
        let gBias = try storage([UInt16](repeating: toBF16(0), count: 512 * 32))
        let uCodes = try storage([UInt32](repeating: 0x22222222, count: 512 * 256))
        let sgCodes = try storage([UInt32](repeating: 0x11111111, count: 256))
        let sgScale = try storage([UInt16](repeating: toBF16(1.0 / 2048.0), count: 32))
        let sgBias = try storage([UInt16](repeating: toBF16(0), count: 32))
        let gateOut = try storage([UInt16](repeating: 0, count: rows * 512))
        let sgOut = try storage([Float](repeating: 0, count: rows))
        let routerLogits = try storage([Float](repeating: 0, count: rows * 256))
        let routes = try storage([UInt32](repeating: 0, count: 64))
        let scores = try storage([Float](repeating: 0, count: 64))
        let groups = try storage([UInt32](repeating: 0, count: 2560))
        let args = try storage([UInt32](repeating: 0, count: 8))
        let dCodes = try storage([UInt32](repeating: 0x11111111, count: 2048 * 64))
        let dScale = try storage([UInt16](repeating: toBF16(1.0 / 512.0), count: 2048 * 8))
        let dBias = try storage([UInt16](repeating: toBF16(0), count: 2048 * 8))
        let sharedOut = try storage([Float](repeating: 0, count: rows * 2048))

        let gpu = mixed.device
        let kernels = try QwenMetalKernels(device: gpu)
        let queue = try XCTUnwrap(gpu.makeCommandQueue())
        let cmd = try XCTUnwrap(queue.makeCommandBuffer())
        let enc = try XCTUnwrap(cmd.makeComputeCommandEncoder())
        var step = SIMD2<UInt32>(0, UInt32(rows))
        enc.setBytes(&step, length: 8, index: 12)
        let op1 = try kernels.operation("routerAndSharedGateUp2", 385 * 256,
                                        [gCodes, gScale, gBias, uCodes, gScale, gBias, sgCodes, sgScale, sgBias, mixed],
                                        highBuffers: [gateOut, sgOut, try storage(routerW), routerLogits])
        op1.encode(enc, rows: rows)
        let op2 = try kernels.operation("selectAndSharedDown2", 129 * 256,
                                        [routerLogits, routes, scores, groups, args, dCodes, dScale, dBias, gateOut, sharedOut])
        op2.encode(enc, rows: rows)
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        XCTAssertEqual(cmd.status, .completed)

        let argsPtr = args.contents().assumingMemoryBound(to: UInt32.self)
        XCTAssertEqual(argsPtr[0], 64)
        XCTAssertEqual(argsPtr[1], 8)
        let sgPtr = sgOut.contents().assumingMemoryBound(to: Float.self)
        let sharedPtr = sharedOut.contents().assumingMemoryBound(to: Float.self)
        let expectedGate = QwenMetalNGrams.rounded(QwenMetalNGrams.rounded(1.0 / (1.0 + exp(-1.0))) * 2.0)
        for r in 0..<rows {
            XCTAssertEqual(sgPtr[r], 1.0, accuracy: 1e-2)
            XCTAssertEqual(sharedPtr[r * 2048], expectedGate, accuracy: 2e-2)
        }
    }

    func testQuantizedDraftLinearAndShortlistRank() throws {
        // Verify draftLinearQ4BF & draftLinearQ8BF with M=2 half4 path.
        let cols = 256, rows = 16
        let x = try storage([UInt16](repeating: toBF16(1.0), count: 8 * cols))
        let scales = try storage([UInt16](repeating: toBF16(1.0 / Float(cols)), count: rows * (cols / 64)))
        let biases = try storage([UInt16](repeating: toBF16(0), count: rows * (cols / 64)))
        for bits in [4, 8] {
            let word: UInt32 = bits == 4 ? 0x22222222 : 0x02020202
            let packed = try storage([UInt32](repeating: word, count: rows * (cols * bits / 32)))
            let y = try storage([UInt16](repeating: 0, count: 8 * rows))
            let name = bits == 4 ? "draftLinearQ4BF" : "draftLinearQ8BF"
            let gpu = x.device
            let kernels = try QwenMetalKernels(device: gpu, enableDraft: true)
            let queue = try XCTUnwrap(gpu.makeCommandQueue())
            let cmd = try XCTUnwrap(queue.makeCommandBuffer())
            let enc = try XCTUnwrap(cmd.makeComputeCommandEncoder())
            var step = SIMD2<UInt32>(0, 8)
            enc.setBytes(&step, length: 8, index: 12)
            let op = try kernels.operation(name, (rows / 2) * 32, [packed, scales, biases, x, y],
                                           SIMD4(UInt32(cols), UInt32(rows), 0, 0), groupOverride: 128)
            op.encode(enc, rows: 8)
            enc.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
            XCTAssertEqual(cmd.status, .completed)
            let outPtr = y.contents().assumingMemoryBound(to: UInt16.self)
            for r in 0..<8 {
                for row in 0..<rows {
                    XCTAssertEqual(fromBF16(outPtr[r * rows + row]), 2.0, accuracy: 2e-2)
                }
            }
        }
    }

    func testAcceptAndPrepareDraftMatchesCPU() throws {
        let gpu = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let kernels = try QwenMetalKernels(device: gpu, enableDraft: true)
        let queue = try XCTUnwrap(gpu.makeCommandQueue())
        let preds = try storage([UInt32](arrayLiteral: 10, 20, 99, 40, 50, 0, 0, 0))
        let dTokens = try storage([UInt32](repeating: 0, count: 8))
        let dStep = try storage([UInt32](repeating: 0, count: 2))

        // Verify mode: tokens [anchor=5, c0=10, c1=20, c2=30, c3=40] -> accepts 2 (10, 20), newAnchor = preds[2] = 99.
        let verifyTokens: [UInt32] = [5, 10, 20, 30, 40]
        var step = SIMD2<UInt32>(100, UInt32(verifyTokens.count))
        let cmd = try XCTUnwrap(queue.makeCommandBuffer())
        let enc = try XCTUnwrap(cmd.makeComputeCommandEncoder())
        verifyTokens.withUnsafeBytes { enc.setBytes($0.baseAddress!, length: $0.count, index: 10) }
        enc.setBytes(&step, length: 8, index: 12)
        let verifyOp = try kernels.operation("acceptAndPrepareDraft", 32, [preds, dTokens, dStep], SIMD4(0, 0, 0, 0))
        verifyOp.encode(enc, rows: verifyTokens.count)
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        XCTAssertEqual(cmd.status, .completed)
        let tokPtr = dTokens.contents().assumingMemoryBound(to: UInt32.self)
        let stepPtr = dStep.contents().assumingMemoryBound(to: UInt32.self)
        XCTAssertEqual(tokPtr[0], 99)
        for i in 1..<8 { XCTAssertEqual(tokPtr[i], 248077) }
        XCTAssertEqual(stepPtr[0], 103) // 100 + 1 + 2 accepted
        XCTAssertEqual(stepPtr[1], 8)

        // Prefill mode: single-row tail prediction at position 2047 -> newPos clamped to 2047, width fits 2056-slot cache.
        var prefillStep = SIMD2<UInt32>(2047, 1)
        let cmd2 = try XCTUnwrap(queue.makeCommandBuffer())
        let enc2 = try XCTUnwrap(cmd2.makeComputeCommandEncoder())
        enc2.setBytes(&prefillStep, length: 8, index: 12)
        let prefillOp = try kernels.operation("acceptAndPrepareDraft", 32, [preds, dTokens, dStep], SIMD4(1, 0, 0, 0))
        prefillOp.encode(enc2, rows: 1)
        enc2.endEncoding()
        cmd2.commit()
        cmd2.waitUntilCompleted()
        XCTAssertEqual(cmd2.status, .completed)
        XCTAssertEqual(tokPtr[0], 10) // preds[0]
        XCTAssertEqual(stepPtr[0], 2047)
        XCTAssertEqual(stepPtr[1], 8)
    }

    func testMppPackAndArgmaxMatchesReference() throws {
        let gpu = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let kernels = try QwenMetalKernels(device: gpu, enableDraft: true)
        guard kernels.hasMPP else { return }
        let queue = try XCTUnwrap(gpu.makeCommandQueue())
        let rows = 64, cols = 2048, blocks = rows / 32, kg = cols / 64
        var packed = [UInt32](repeating: 0x11111111, count: rows * (cols / 8))
        let scales = [UInt16](repeating: toBF16(0.0009765625), count: rows * kg)
        let biases = [UInt16](repeating: toBF16(0), count: rows * kg)
        // Tie row 7 and row 39 with highest weight -> row 7 must win tie-break.
        for j in 0..<(cols / 8) {
            packed[7 * (cols / 8) + j] = 0x55555555
            packed[39 * (cols / 8) + j] = 0x55555555
        }
        let wOut = try XCTUnwrap(gpu.makeBuffer(length: blocks * kg * 64 * 16, options: .storageModeShared))
        let sOut = try XCTUnwrap(gpu.makeBuffer(length: blocks * kg * 32 * 2, options: .storageModeShared))
        let bOut = try XCTUnwrap(gpu.makeBuffer(length: blocks * kg * 32 * 2, options: .storageModeShared))
        let packPSO = try XCTUnwrap(kernels.programs["mppPackGroupAffineQ4"])
        let packCmd = try XCTUnwrap(queue.makeCommandBuffer())
        let packEnc = try XCTUnwrap(packCmd.makeComputeCommandEncoder())
        packEnc.setComputePipelineState(packPSO)
        packEnc.setBuffer(try storage(packed), offset: 0, index: 0)
        packEnc.setBuffer(try storage(scales), offset: 0, index: 1)
        packEnc.setBuffer(try storage(biases), offset: 0, index: 2)
        packEnc.setBuffer(wOut, offset: 0, index: 3)
        packEnc.setBuffer(sOut, offset: 0, index: 4)
        packEnc.setBuffer(bOut, offset: 0, index: 5)
        var pDims = SIMD4<UInt32>(UInt32(cols), UInt32(rows), 0, 0)
        packEnc.setBytes(&pDims, length: 16, index: 11)
        packEnc.dispatchThreadgroups(MTLSize(width: blocks, height: kg, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        packEnc.endEncoding()
        packCmd.commit()
        packCmd.waitUntilCompleted()
        XCTAssertEqual(packCmd.status, .completed)

        let xBuf = try storage([UInt16](repeating: toBF16(1.0), count: 7 * cols))
        let pVals = try storage([Float](repeating: -Float.infinity, count: 7 * blocks))
        let pIdxs = try storage([UInt32](repeating: UInt32.max, count: 7 * blocks))
        let pred = try storage([UInt32](repeating: 999, count: 7))
        let cmd = try XCTUnwrap(queue.makeCommandBuffer())
        let enc = try XCTUnwrap(cmd.makeComputeCommandEncoder())
        var step = SIMD2<UInt32>(0, 7)
        enc.setBytes(&step, length: 8, index: 12)
        let headOp = try kernels.operation("mppLmHeadArgmaxQ4", blocks * 64,
                                           [wOut, sOut, bOut, xBuf, pVals, pIdxs],
                                           SIMD4(UInt32(cols), UInt32(rows), 0, 0), groupOverride: 64)
        headOp.encode(enc, rows: 7)
        let redOp = try kernels.operation("bestTokenReduce", 256, [pVals, pIdxs, pred], SIMD4(UInt32(blocks), 0, 0, 0))
        redOp.encode(enc, rows: 7)
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        XCTAssertEqual(cmd.status, .completed)
        let winners = pred.contents().assumingMemoryBound(to: UInt32.self)
        for r in 0..<7 { XCTAssertEqual(winners[r], 7) }
    }

    func testBatchedPrefillKernelsMatchSingleRow() throws {
        // Test rows = 19 (non-multiple of 8, crosses the 16-row tile boundary) across batched prefill kernels.
        let rows = 19
        let gpu = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let kernels = try QwenMetalKernels(device: gpu, enableDraft: true)
        let queue = try XCTUnwrap(gpu.makeCommandQueue())
        var low = [UInt16](repeating: 0, count: rows * 260)
        var hcNormal = [UInt16](repeating: 0, count: rows * 8192)
        for r in 0..<rows {
            let lv = toBF16(Float((r % 4) + 1) * 0.5)
            for c in 0..<256 { low[r * 260 + c] = lv }
            for s in 0..<4 {
                let hv = toBF16(Float(s + 1))
                for i in 0..<2048 { hcNormal[r * 8192 + s * 2048 + i] = hv }
            }
        }
        let interleavedRows = 2048 * 4
        let upPacked = try storage([UInt32](repeating: 0x11111111, count: interleavedRows * 32))
        let upScales = try storage([UInt16](repeating: toBF16(1.0 / 256.0), count: interleavedRows * 4))
        let upBiases = try storage([UInt16](repeating: toBF16(0), count: interleavedRows * 4))
        let mixed = try storage([UInt16](repeating: 0, count: rows * 2048))
        let cmd = try XCTUnwrap(queue.makeCommandBuffer())
        let enc = try XCTUnwrap(cmd.makeComputeCommandEncoder())
        var step = SIMD2<UInt32>(0, UInt32(rows))
        enc.setBytes(&step, length: 8, index: 12)
        var upOp = try kernels.operation("hcUpMix1", 2048 * 16,
                                         [upPacked, upScales, upBiases, try storage(low), try storage(hcNormal), mixed],
                                         SIMD4(256, 8192, 4, 0), groupOverride: 128)
        upOp.prefill = kernels.programs["hcUpMixP"]
        upOp.encode(enc, rows: rows)
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        XCTAssertEqual(cmd.status, .completed)
        let outPtr = mixed.contents().assumingMemoryBound(to: UInt16.self)
        for r in 0..<rows {
            let gateVal = QwenMetalNGrams.rounded(Float((r % 4) + 1) * 0.5)
            let sig = QwenMetalNGrams.rounded(1.0 / (1.0 + exp(-gateVal)))
            var acc: Float = 0
            for s in 1...4 { acc += QwenMetalNGrams.rounded(Float(s) * sig) }
            let expected = QwenMetalNGrams.rounded(acc * 0.25)
            XCTAssertEqual(fromBF16(outPtr[r * 2048]), expected, accuracy: 2e-2)
            XCTAssertEqual(fromBF16(outPtr[r * 2048 + 2047]), expected, accuracy: 2e-2)
        }
    }

    func testQsaSparseAttentionSelectsNeedlePast2048() throws {
        let gpu = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let kernels = try QwenMetalKernels(device: gpu, enableDraft: true)
        let queue = try XCTUnwrap(gpu.makeCommandQueue())
        let cap = 2304 // > 2048 (576 compressed 4-token blocks)
        let maxBlocks = cap / 4
        let queryPos = 2100 // visible = 2101, visibleBlocks = 525 (> 512), tail = 1 (pos 2100)
        // Plant a strong key at needleBlock = 7 (positions 28..31) and zeros everywhere else.
        var compK = [UInt16](repeating: 0, count: maxBlocks * 128)
        for d in 0..<128 { compK[7 * 128 + d] = toBF16(4.0) }
        var indexQ = [Float](repeating: 0, count: 4 * 128)
        for h in 0..<4 { for d in 0..<128 { indexQ[h * 128 + d] = 1.0 } }
        let blockKeys = try storage([UInt32](repeating: 0, count: maxBlocks))
        let selectedBlocks = try storage([UInt32](repeating: 0, count: 512))

        // Build KV cache: needle token 28 has large K matching rotated Q and V = 7.0; all others K = 0, V = 0.
        var cache = [UInt16](repeating: 0, count: cap * 1024)
        for d in 0..<256 {
            cache[28 * 1024 + d] = toBF16(2.0) // kv head 0 K
            cache[28 * 1024 + 512 + d] = toBF16(7.0) // kv head 0 V
        }
        var rotated = [Float](repeating: 0, count: 4096)
        for d in 0..<256 { rotated[d] = 2.0 } // head 0 Q
        let qBuf = try storage([Float](repeating: 0, count: 8192)) // gate = 0 -> sigmoid(0) = 0.5
        let outBuf = try storage([UInt16](repeating: 0, count: 4096))

        let cmd = try XCTUnwrap(queue.makeCommandBuffer())
        let enc = try XCTUnwrap(cmd.makeComputeCommandEncoder())
        var step = SIMD2<UInt32>(UInt32(queryPos), 1)
        enc.setBytes(&step, length: 8, index: 12)
        let selOp = try kernels.operation(
            "qsaSelectBlocks", 256,
            [try storage(indexQ), try storage(compK), blockKeys, selectedBlocks],
            SIMD4(UInt32(maxBlocks), 0, 0, 0), groupOverride: 256
        )
        selOp.encode(enc, rows: 1)
        let attOp = try kernels.operation(
            "attendBF", 16 * 256,
            [try storage(rotated), try storage(cache), qBuf, outBuf, selectedBlocks]
        )
        attOp.encode(enc, rows: 1)
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        XCTAssertEqual(cmd.status, .completed)

        let selPtr = selectedBlocks.contents().assumingMemoryBound(to: UInt32.self)
        let chosen = Set((0..<512).map { selPtr[$0] })
        XCTAssertEqual(chosen.count, 512)
        XCTAssertTrue(chosen.contains(7), "Needle block 7 must be in top-512 selected blocks")
        let outPtr = outBuf.contents().assumingMemoryBound(to: UInt16.self)
        // Softmax puts ~1.0 weight on token 28 (dotQK = 256*4/16 = 64 >> 0), V = 7.0, gate = sigmoid(0) = 0.5 -> 3.5.
        XCTAssertEqual(fromBF16(outPtr[0]), 3.5, accuracy: 0.1)
    }

    func testLogitsReadoutMatchesReference() throws {
        let gpu = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let kernels = try QwenMetalKernels(device: gpu, enableDraft: true)
        let queue = try XCTUnwrap(gpu.makeCommandQueue())
        let rows = 64, cols = 2048, kg = cols / 64
        var packed = [UInt32](repeating: 0x11111111, count: rows * (cols / 8))
        for j in 0..<(cols / 8) { packed[13 * (cols / 8) + j] = 0x44444444 }
        let scales = [UInt16](repeating: toBF16(1.0 / 2048.0), count: rows * kg)
        let biases = [UInt16](repeating: toBF16(0), count: rows * kg)
        let xBuf = try storage([UInt16](repeating: toBF16(1.0), count: cols))
        let logitsBuf = try storage([Float](repeating: -1, count: rows))

        // Metal 3 lmHeadLogits
        let cmd = try XCTUnwrap(queue.makeCommandBuffer())
        let enc = try XCTUnwrap(cmd.makeComputeCommandEncoder())
        let op3 = try kernels.operation(
            "lmHeadLogits", (rows / 2) * 32,
            [try storage(packed), try storage(scales), try storage(biases), xBuf, logitsBuf],
            groupOverride: 128
        )
        op3.encode(enc, rows: 1)
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        XCTAssertEqual(cmd.status, .completed)
        let ptr = logitsBuf.contents().assumingMemoryBound(to: Float.self)
        XCTAssertEqual(ptr[0], 1.0, accuracy: 1e-2)
        XCTAssertEqual(ptr[13], 4.0, accuracy: 1e-2)

        if kernels.hasMPP {
            let blocks = rows / 32
            let wOut = try XCTUnwrap(gpu.makeBuffer(length: blocks * kg * 64 * 16, options: .storageModeShared))
            let sOut = try XCTUnwrap(gpu.makeBuffer(length: blocks * kg * 32 * 2, options: .storageModeShared))
            let bOut = try XCTUnwrap(gpu.makeBuffer(length: blocks * kg * 32 * 2, options: .storageModeShared))
            let packPSO = try XCTUnwrap(kernels.programs["mppPackGroupAffineQ4"])
            let pCmd = try XCTUnwrap(queue.makeCommandBuffer())
            let pEnc = try XCTUnwrap(pCmd.makeComputeCommandEncoder())
            pEnc.setComputePipelineState(packPSO)
            pEnc.setBuffer(try storage(packed), offset: 0, index: 0)
            pEnc.setBuffer(try storage(scales), offset: 0, index: 1)
            pEnc.setBuffer(try storage(biases), offset: 0, index: 2)
            pEnc.setBuffer(wOut, offset: 0, index: 3)
            pEnc.setBuffer(sOut, offset: 0, index: 4)
            pEnc.setBuffer(bOut, offset: 0, index: 5)
            var dims = SIMD4<UInt32>(UInt32(cols), UInt32(rows), 0, 0)
            pEnc.setBytes(&dims, length: 16, index: 11)
            pEnc.dispatchThreadgroups(MTLSize(width: blocks, height: kg, depth: 1),
                                      threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            pEnc.endEncoding()
            pCmd.commit()
            pCmd.waitUntilCompleted()

            let mppLogits = try storage([Float](repeating: -1, count: rows))
            let mCmd = try XCTUnwrap(queue.makeCommandBuffer())
            let mEnc = try XCTUnwrap(mCmd.makeComputeCommandEncoder())
            let op4 = try kernels.operation(
                "mppLmHeadLogitsQ4", blocks * 64, [wOut, sOut, bOut, xBuf, mppLogits], dims, groupOverride: 64
            )
            op4.encode(mEnc, rows: 1)
            mEnc.endEncoding()
            mCmd.commit()
            mCmd.waitUntilCompleted()
            XCTAssertEqual(mCmd.status, .completed)
            let mPtr = mppLogits.contents().assumingMemoryBound(to: Float.self)
            XCTAssertEqual(mPtr[0], 1.0, accuracy: 1e-2)
            XCTAssertEqual(mPtr[13], 4.0, accuracy: 1e-2)
        }
    }

    func testSlidingDraftCacheWrapsPast2048() throws {
        let gpu = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let kernels = try QwenMetalKernels(device: gpu, enableDraft: true)
        let queue = try XCTUnwrap(gpu.makeCommandQueue())
        let cache = try storage([UInt16](repeating: 0, count: 2056 * 256))
        let kBuf = try storage([Float](repeating: 1.0, count: 256))
        let vBuf = try storage([Float](repeating: 3.0, count: 256))
        let knBuf = try storage([UInt16](repeating: toBF16(1.0), count: 128))
        let qBuf = try storage([Float](repeating: 1.0, count: 2048))
        let outBuf = try storage([UInt16](repeating: 0, count: 2048))

        let cmd = try XCTUnwrap(queue.makeCommandBuffer())
        let enc = try XCTUnwrap(cmd.makeComputeCommandEncoder())
        var step = SIMD2<UInt32>(2100, 1) // past 2056 -> wraps to slot 44
        enc.setBytes(&step, length: 8, index: 12)
        let rotOp = try kernels.operation("draftRotaryBF", 2 * 32, [kBuf, vBuf, knBuf, cache, qBuf, knBuf])
        rotOp.encode(enc, rows: 1)
        let attOp = try kernels.operation("draftAttentionBF", 16 * 256, [qBuf, cache, outBuf])
        attOp.encode(enc, rows: 1)
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        XCTAssertEqual(cmd.status, .completed)
        let cachePtr = cache.contents().assumingMemoryBound(to: UInt16.self)
        XCTAssertEqual(fromBF16(cachePtr[44 * 512 + 256]), 3.0, accuracy: 1e-2)
    }

    func testDraftValidationRejectsMissingIncompatibleAndCorruptWeights() throws {
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("qwen4-draft-val-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        // Missing config.json fails.
        XCTAssertThrowsError(try QwenMetalDraft.validate(root: tmp))

        // Valid config.json, missing model.safetensors fails.
        let validConfig = """
        {
          "architectures": ["DFlash2DraftModel"],
          "dflash_config": {
            "target_layer_ids": [19, 23, 27, 31, 35],
            "block_size": 8, "mask_token_id": 248077,
            "conv_kernel_size": 2, "conv_group_size": 16,
            "selector_rank": 256, "selector_top_k": 16
          },
          "rope_parameters": { "rope_theta": 10000000, "partial_rotary_factor": 1.0 },
          "hidden_size": 2048, "num_hidden_layers": 5,
          "num_attention_heads": 16, "num_key_value_heads": 2,
          "head_dim": 128, "intermediate_size": 6144,
          "sliding_window": 2048, "vocab_size": 248320,
          "rms_norm_eps": 1e-6, "hidden_act": "silu"
        }
        """
        try Data(validConfig.utf8).write(to: tmp.appendingPathComponent("config.json"))
        XCTAssertThrowsError(try QwenMetalDraft.validate(root: tmp))

        // Corrupt (too small) model.safetensors fails.
        let weightsURL = tmp.appendingPathComponent("model.safetensors")
        try Data([0, 1, 2, 3]).write(to: weightsURL)
        XCTAssertThrowsError(try QwenMetalDraft.validate(root: tmp))

        // Valid size, mismatched SHA-256 fails; matching SHA-256 succeeds.
        let payload = Data(repeating: 0xAB, count: 64)
        try payload.write(to: weightsURL)
        let goodHash = SHA256.hash(data: payload).map { String(format: "%02x", $0) }.joined()
        XCTAssertThrowsError(try QwenMetalDraft.validate(root: tmp, expectedWeightsSHA256: String(repeating: "0", count: 64)))
        XCTAssertNoThrow(try QwenMetalDraft.validate(root: tmp, expectedWeightsSHA256: goodHash))
    }

    func testQuantizedKVQ8AndQ4MatchBF16Reference() throws {
        let gpu = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let queue = try XCTUnwrap(gpu.makeCommandQueue())
        let kernels = try QwenMetalKernels(device: gpu, enableDraft: false)
        let seqLen = 12
        let qBuf = try QwenMetalPlan.allocate(gpu, 8192)
        let kBuf = try QwenMetalPlan.allocate(gpu, 512)
        let vBuf = try QwenMetalPlan.allocate(gpu, 512)
        let qNorm = try QwenMetalPlan.allocateBytes(gpu, 256 * 2)
        let kNorm = try QwenMetalPlan.allocateBytes(gpu, 256 * 2)
        let rotatedBF = try QwenMetalPlan.allocate(gpu, 4096)
        let rotatedQ8 = try QwenMetalPlan.allocate(gpu, 4096)
        let rotatedQ4 = try QwenMetalPlan.allocate(gpu, 4096)
        let cacheBF = try QwenMetalPlan.allocateBytes(gpu, seqLen * NativeKVCachePrecision.bf16.bytesPerToken)
        let cacheQ8 = try QwenMetalPlan.allocateBytes(gpu, seqLen * NativeKVCachePrecision.affine8.bytesPerToken)
        let cacheQ4 = try QwenMetalPlan.allocateBytes(gpu, seqLen * NativeKVCachePrecision.affine4.bytesPerToken)
        let mropePos = try QwenMetalPlan.allocateBytes(gpu, 16)
        let selBlocks = try QwenMetalPlan.allocate(gpu, 512)
        let outBF = try QwenMetalPlan.allocateBytes(gpu, 4096 * 2)
        let outQ8 = try QwenMetalPlan.allocateBytes(gpu, 4096 * 2)
        let outQ4 = try QwenMetalPlan.allocateBytes(gpu, 4096 * 2)

        let qNormPtr = qNorm.contents().assumingMemoryBound(to: UInt16.self)
        let kNormPtr = kNorm.contents().assumingMemoryBound(to: UInt16.self)
        for i in 0..<256 {
            qNormPtr[i] = toBF16(1.0)
            kNormPtr[i] = toBF16(1.0)
        }
        let qPtr = qBuf.contents().assumingMemoryBound(to: Float.self)
        let kPtr = kBuf.contents().assumingMemoryBound(to: Float.self)
        let vPtr = vBuf.contents().assumingMemoryBound(to: Float.self)

        for pos in 0..<seqLen {
            for i in 0..<8192 { qPtr[i] = sin(Float(pos * 13 + i) * 0.017) * 0.7 }
            for i in 0..<512 {
                kPtr[i] = cos(Float(pos * 19 + i) * 0.023) * 0.8
                vPtr[i] = sin(Float(pos * 29 + i) * 0.031) * 0.9
            }
            let rotOps: [(String, MTLBuffer, MTLBuffer)] = [
                ("rotary", rotatedBF, cacheBF),
                ("rotaryQ8", rotatedQ8, cacheQ8),
                ("rotaryQ4", rotatedQ4, cacheQ4),
            ]
            guard let cmd = queue.makeCommandBuffer(), let enc = cmd.makeComputeCommandEncoder() else {
                XCTFail("Command encoder failed"); return
            }
            var step = SIMD2<UInt32>(UInt32(pos), 1)
            enc.setBytes(&step, length: 8, index: 12)
            for (name, rotOut, cache) in rotOps {
                let op = try kernels.operation(name, 18 * 256, [qBuf, kBuf, vBuf, qNorm, kNorm, rotOut, cache, mropePos])
                op.encode(enc, rows: 1)
            }
            if pos == seqLen - 1 {
                let attOps: [(String, MTLBuffer, MTLBuffer, MTLBuffer)] = [
                    ("attendBF", rotatedBF, cacheBF, outBF),
                    ("attendQ8", rotatedQ8, cacheQ8, outQ8),
                    ("attendQ4", rotatedQ4, cacheQ4, outQ4),
                ]
                for (name, rotIn, cache, out) in attOps {
                    let op = try kernels.operation(name, 16 * 256, [rotIn, cache, qBuf, out, selBlocks])
                    op.encode(enc, rows: 1)
                }
            }
            enc.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
            XCTAssertEqual(cmd.status, .completed)
        }

        let refPtr = outBF.contents().assumingMemoryBound(to: UInt16.self)
        let q8Ptr = outQ8.contents().assumingMemoryBound(to: UInt16.self)
        let q4Ptr = outQ4.contents().assumingMemoryBound(to: UInt16.self)
        var maxQ8Diff: Float = 0
        var maxQ4Diff: Float = 0
        for i in 0..<4096 {
            let ref = fromBF16(refPtr[i])
            maxQ8Diff = max(maxQ8Diff, abs(ref - fromBF16(q8Ptr[i])))
            maxQ4Diff = max(maxQ4Diff, abs(ref - fromBF16(q4Ptr[i])))
        }
        XCTAssertLessThan(maxQ8Diff, 0.02, "Q8 KV attention should closely match BF16")
        XCTAssertLessThan(maxQ4Diff, 0.15, "Q4 KV attention should approximate BF16 within quantization noise")
    }

    func testMultimodalEmbedAndInterleavedMRoPE() throws {
        let gpu = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let queue = try XCTUnwrap(gpu.makeCommandQueue())
        let kernels = try QwenMetalKernels(device: gpu, enableDraft: false)

        // 1. Verify embedMultimodal replaces masked rows with exact BF16 vision embeddings.
        let packed = try QwenMetalPlan.allocate(gpu, 2 * 256)
        let scales = try QwenMetalPlan.allocateBytes(gpu, 2 * 32 * 2)
        let biases = try QwenMetalPlan.allocateBytes(gpu, 2 * 32 * 2)
        let hidden = try QwenMetalPlan.allocate(gpu, 2 * 8192)
        let visionEmbeds = try QwenMetalPlan.allocateBytes(gpu, 2 * 2048 * 2)
        let visionMask = try QwenMetalPlan.allocateBytes(gpu, 2)
        let sPtr = scales.contents().assumingMemoryBound(to: UInt16.self)
        let bPtr = biases.contents().assumingMemoryBound(to: UInt16.self)
        for i in 0..<64 { sPtr[i] = toBF16(0.0); bPtr[i] = toBF16(1.5) }
        let visPtr = visionEmbeds.contents().assumingMemoryBound(to: UInt16.self)
        for c in 0..<2048 { visPtr[2048 + c] = toBF16(Float(c % 7) - 3.0) }
        let maskPtr = visionMask.contents().assumingMemoryBound(to: UInt8.self)
        maskPtr[0] = 0; maskPtr[1] = 1

        let tokens: [UInt32] = [0, 1]
        let embedOp = try kernels.operation("embedMultimodal", 2048, [packed, scales, biases, hidden, visionEmbeds, visionMask])
        guard let cmd = queue.makeCommandBuffer(), let enc = cmd.makeComputeCommandEncoder() else {
            XCTFail("Encoder failed"); return
        }
        tokens.withUnsafeBytes { enc.setBytes($0.baseAddress!, length: $0.count, index: 10) }
        embedOp.encode(enc, rows: 2)
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        XCTAssertEqual(cmd.status, .completed)

        let hPtr = hidden.contents().assumingMemoryBound(to: Float.self)
        XCTAssertEqual(hPtr[0], 1.5, accuracy: 1e-3)
        XCTAssertEqual(hPtr[2048], 1.5, accuracy: 1e-3)
        XCTAssertEqual(hPtr[8192 + 5], 2.0, accuracy: 1e-3)
        XCTAssertEqual(hPtr[8192 + 6144 + 5], 2.0, accuracy: 1e-3)

        // 2. Verify rotary interleaved 3D MRoPE matches mrope_section [11, 11, 10] reference.
        let qBuf = try QwenMetalPlan.allocate(gpu, 8192)
        let kBuf = try QwenMetalPlan.allocate(gpu, 512)
        let vBuf = try QwenMetalPlan.allocate(gpu, 512)
        let normBuf = try QwenMetalPlan.allocateBytes(gpu, 256 * 2)
        let rotated = try QwenMetalPlan.allocate(gpu, 4096)
        let cache = try QwenMetalPlan.allocateBytes(gpu, 2048)
        let mropeBuf = try QwenMetalPlan.allocateBytes(gpu, 16)
        let nPtr = normBuf.contents().assumingMemoryBound(to: UInt16.self)
        for i in 0..<256 { nPtr[i] = toBF16(1.0) }
        let qIn = qBuf.contents().assumingMemoryBound(to: Float.self)
        for i in 0..<256 { qIn[i] = Float((i % 5) + 1) * 0.25 }
        let pos3 = SIMD4<UInt32>(3, 17, 29, 0)
        mropeBuf.contents().assumingMemoryBound(to: SIMD4<UInt32>.self)[0] = pos3

        let rotOp = try kernels.operation(
            "rotary", 18 * 256, [qBuf, kBuf, vBuf, normBuf, normBuf, rotated, cache, mropeBuf],
            SIMD4<UInt32>(1, 0, 0, 0)
        )
        guard let cmd2 = queue.makeCommandBuffer(), let enc2 = cmd2.makeComputeCommandEncoder() else {
            XCTFail("Encoder failed"); return
        }
        var step = SIMD2<UInt32>(0, 1)
        enc2.setBytes(&step, length: 8, index: 12)
        rotOp.encode(enc2, rows: 1)
        enc2.endEncoding()
        cmd2.commit()
        cmd2.waitUntilCompleted()
        XCTAssertEqual(cmd2.status, .completed)

        let outQ = rotated.contents().assumingMemoryBound(to: Float.self)
        var sqSum: Float = 0
        for i in 0..<256 { sqSum += qIn[i] * qIn[i] }
        let inv = 1.0 / sqrt(sqSum / 256.0 + 1e-6)
        for p in 0..<32 {
            let axis: Int = (p % 3 == 1) ? 1 : ((p % 3 == 2 && p < 30) ? 2 : 0)
            let axisPos = Float(axis == 0 ? pos3.x : (axis == 1 ? pos3.y : pos3.z))
            let theta = axisPos * pow(1e7, -Float(p) / 32.0)
            let x0 = qIn[p] * inv
            let x1 = qIn[p + 32] * inv
            let expected0 = x0 * cos(theta) - x1 * sin(theta)
            XCTAssertEqual(outQ[p], expected0, accuracy: 0.02, "MRoPE mismatch at pair \(p) (axis \(axis))")
        }
    }

    func testLoRADeltaKernelsMatchReference() throws {
        let gpu = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let queue = try XCTUnwrap(gpu.makeCommandQueue())
        let kernels = try QwenMetalKernels(device: gpu, enableDraft: false)
        let inDim = 512, outDim = 256, rank = 8, rows = 3
        let scale: Float = 0.5

        let xBuf = try QwenMetalPlan.allocateBytes(gpu, rows * inDim * 2)
        let aBuf = try QwenMetalPlan.allocate(gpu, rank * inDim)
        let bBuf = try QwenMetalPlan.allocate(gpu, outDim * rank)
        let tmpBuf = try QwenMetalPlan.allocate(gpu, rows * rank)
        let yBuf = try QwenMetalPlan.allocate(gpu, rows * outDim)

        let xPtr = xBuf.contents().assumingMemoryBound(to: UInt16.self)
        let aPtr = aBuf.contents().assumingMemoryBound(to: Float.self)
        let bPtr = bBuf.contents().assumingMemoryBound(to: Float.self)
        let yPtr = yBuf.contents().assumingMemoryBound(to: Float.self)
        var xF = [Float](repeating: 0, count: rows * inDim)
        for i in 0..<xF.count {
            let bf = toBF16(sin(Float(i) * 0.03) * 0.5)
            xPtr[i] = bf
            xF[i] = fromBF16(bf)
        }
        for i in 0..<(rank * inDim) { aPtr[i] = cos(Float(i) * 0.05) * 0.1 }
        for i in 0..<(outDim * rank) { bPtr[i] = sin(Float(i) * 0.07) * 0.2 }
        var yInit = [Float](repeating: 0, count: rows * outDim)
        for i in 0..<yInit.count {
            yInit[i] = Float((i % 11) - 5) * 0.25
            yPtr[i] = yInit[i]
        }

        let downOp = try kernels.operation(
            "loraDownBF", rank * 256, [xBuf, aBuf, tmpBuf],
            SIMD4(UInt32(inDim), UInt32(rank), 0, 0), groupOverride: 256
        )
        let upOp = try kernels.operation(
            "loraUpAddF32", outDim, [tmpBuf, bBuf, yBuf],
            SIMD4(UInt32(rank), UInt32(outDim), UInt32(outDim), scale.bitPattern)
        )
        guard let cmd = queue.makeCommandBuffer(), let enc = cmd.makeComputeCommandEncoder() else {
            XCTFail("Encoder failed"); return
        }
        downOp.encode(enc, rows: rows)
        upOp.encode(enc, rows: rows)
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        XCTAssertEqual(cmd.status, .completed)

        var maxErr: Float = 0
        for row in 0..<rows {
            var h = [Float](repeating: 0, count: rank)
            for r in 0..<rank {
                var sum: Float = 0
                for k in 0..<inDim { sum += xF[row * inDim + k] * aPtr[r * inDim + k] }
                h[r] = sum
            }
            for col in 0..<outDim {
                var delta: Float = 0
                for r in 0..<rank { delta += h[r] * bPtr[col * rank + r] }
                let expected = yInit[row * outDim + col] + scale * delta
                maxErr = max(maxErr, abs(yPtr[row * outDim + col] - expected))
            }
        }
        XCTAssertLessThan(maxErr, 0.02, "LoRA delta kernel output should match CPU reference")
    }
}
#endif
