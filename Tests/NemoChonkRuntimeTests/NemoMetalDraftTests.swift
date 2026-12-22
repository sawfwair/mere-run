#if os(macOS) && arch(arm64)
import Metal
import XCTest
@testable import MereRunNemoChonkModel

final class NemoMetalDraftTests: XCTestCase {
    func testVerificationStopsAtFirstMismatchAndReservesOutput() {
        XCTAssertEqual((-1...5).map { NemoVerification.proposalCount(remaining: $0) }, [0, 0, 0, 0, 1, 2, 2])
        for matches in 0...2 {
            var verification = NemoVerification(rows: 3)
            for i in 0..<matches {
                XCTAssertTrue(verification.accept(i, expected: i))
                XCTAssertEqual(verification.row, i+1)
            }
            XCTAssertFalse(verification.accept(9, expected: matches == 2 ? 9 : 7))
            XCTAssertEqual(verification.row, matches)
            verification = NemoVerification()
            XCTAssertFalse(verification.accept(9, expected: 9))
        }
    }

    func testShortlistUsesCurrentRowsAndOnlyVisibleTokens() throws {
        let gpu = try NemoMetalTestGPU()
        let vocab = 262144, count = NemoMetalDraft.candidates
        var scores = [Float](repeating: -10, count: 3*vocab)
        let step = NemoMetalDraft.buckets
        scores[17+step] = 3
        scores[vocab+17+2*step] = 4
        scores[2*vocab+17+3*step] = 5
        let logits = try gpu.buffer(scores)
        let ids = try gpu.buffer([UInt32](arrayLiteral: 245998, 175001, 219002, 99))
        let choices = try gpu.buffer([UInt32](repeating: .max, count: count))
        let recent = step + NemoMetalDraft.common
        for rows in [3, 2, 1] {
            try gpu.run("shortlist", [logits, ids, choices], count, .once, 2, rows)
            let result = choices.contents().assumingMemoryBound(to: UInt32.self)
            XCTAssertEqual(result[17], UInt32(17+rows*step))
            XCTAssertEqual(result[step+51], 51)
            XCTAssertEqual(result[recent], 219002)
            XCTAssertEqual(result[recent+2], 245998)
            XCTAssertEqual(result[recent+3], 0)
        }
    }

    func testDraftScoresGatherWeightsAndBreakTiesByTokenID() throws {
        let gpu = try NemoMetalTestGPU()
        let width = 3072
        var weights = [UInt16](repeating: 0, count: 8*width)
        weights[6*width] = 0x4000
        weights[3*width] = 0x4000
        weights[1*width] = 0x3f80
        let x = try gpu.buffer([Float](repeating: 1, count: width))
        let w = try gpu.buffer(weights)
        var tokens = [UInt32](repeating: 1, count: 512)
        tokens[1] = 6
        tokens[257] = 3
        let choices = try gpu.buffer(tokens)
        let scores = try gpu.buffer([Float](repeating: .nan, count: tokens.count))
        let ids = try gpu.buffer([UInt32](repeating: .max, count: 8))
        let head = try NemoMetalOperation(pipelines: [gpu.pipeline("draftScores")], buffers: [x, w, choices, scores],
                                         threads: tokens.count*32, input: width, output: 0, mode: .rows)
        let proposal = try NemoMetalOperation(pipelines: [gpu.pipeline("proposal")], buffers: [scores, ids, choices],
                                             threads: 256, input: tokens.count, output: 0, mode: .rows)
        try gpu.encode([head, proposal], position: 4, rows: 1)
        let result = scores.contents().assumingMemoryBound(to: Float.self)
        XCTAssertEqual(result[1], 2)
        XCTAssertEqual(result[257], 2)
        XCTAssertEqual(result[12], 1)
        XCTAssertEqual(ids.contents().assumingMemoryBound(to: UInt32.self)[6], 3)
    }

    func testRecurrentStateCanResumeFromEachVerifiedRow() throws {
        let gpu = try NemoMetalTestGPU()
        let stride = 24*64*128
        let q = try gpu.buffer([Float](repeating: 0.125, count: 3*24*128))
        let k = try gpu.buffer([Float](repeating: 0.0625, count: 3*72*128))
        let v = try gpu.buffer([Float](repeating: 1, count: 3*72*64))
        let factors = try gpu.buffer([Float](repeating: 0.5, count: 3*24*4))
        let state = try gpu.buffer([Float](repeating: .nan, count: 3*stride))
        let output = try gpu.buffer([Float](repeating: 0, count: 3*24*64))
        let op = try NemoMetalOperation(pipelines: [gpu.pipeline("delta")], buffers: [q, k, v, factors, state, output],
                                        threads: 24*64*32, input: 0, output: 0, mode: .once)
        for position in 0..<3 { try gpu.encode([op], position: position, rows: 1) }
        let expected = Data(bytes: state.contents(), count: state.length)
        memset(state.contents(), 0xff, state.length)
        try gpu.encode([op], rows: 3)
        XCTAssertEqual(Data(bytes: state.contents(), count: state.length), expected)
        for committed in [1, 2] {
            // Reject everything after this prefix and replay from the retained state.
            let offset = committed*stride*4
            memset(state.contents().advanced(by: offset), 0xff, state.length-offset)
            try gpu.encode([op], position: committed, rows: 3-committed)
            XCTAssertEqual(Data(bytes: state.contents(), count: state.length), expected)
        }
    }
}
#endif
