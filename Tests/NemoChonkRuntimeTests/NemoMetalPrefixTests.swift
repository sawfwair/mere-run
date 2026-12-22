#if os(macOS) && arch(arm64)
import Metal
import MLX
import MereRunMLXTestSupport
import XCTest
@testable import MereRunNemoChonkModel

final class NemoMetalPrefixTests: MLXTestCase {
    func testBoundariesLeaveFinalReadoutAndLimitHistory() {
        XCTAssertTrue(NemoMetalPrefix.boundaries(for: 4095).isEmpty)
        for n in stride(from: 4096, to: NemoMetalDecoder.capacity, by: 511) {
            let points = NemoMetalPrefix.boundaries(for: n)
            XCTAssertLessThanOrEqual(points.count, 5)
            XCTAssertEqual(points, Set(points).sorted())
            XCTAssertTrue(points.allSatisfy { $0 > 0 && $0 < n && $0.isMultiple(of: 512) })
            XCTAssertEqual(points.last, (n-1)/512*512)
            XCTAssertEqual(points.dropLast().last, (n-1)/512*512-512)
        }
    }

    func testDocumentAnchorSurvivesLongReplies() {
        let end = 125_440
        let point = end - 512
        for n in [end + 1, end + 4096, end + 8192, end + 65_536] {
            let points = NemoMetalPrefix.boundaries(for: n, documentEnd: end)
            XCTAssertTrue(points.contains(point))
            XCTAssertEqual(points, Set(points).sorted())
            XCTAssertLessThanOrEqual(points.count, 5)
        }
    }

    func testEditsStillReuseEarlierCheckpointsAfterALongReplyAndBranch() {
        var prefix = NemoMetalPrefix()
        var ids = [UInt32](repeating: 0, count: 35_019)
        func request(_ count: Int, edit: Int? = nil) -> Int {
            var tokens = [Int](repeating: 121, count: count)
            if let edit { tokens[edit] = 456 }
            let points = NemoMetalPrefix.boundaries(for: count, documentEnd: 32_136)
            let match = ids.withUnsafeBufferPointer { prefix.match(tokens, previous: $0.baseAddress!, draft: true) }
            prefix.resume(at: match, history: [], retaining: points)
            for point in points where point > match { prefix.save(at: point, history: []) }
            ids = tokens.map(UInt32.init)
            return match
        }
        XCTAssertEqual(request(32_137), 0)
        XCTAssertEqual(request(35_019), 31_744)
        XCTAssertEqual(request(32_158), 31_744)
        XCTAssertEqual(request(32_137, edit: 30_080), 24_576)
        XCTAssertEqual(request(32_137, edit: 16_500), 16_384)
        XCTAssertEqual(request(32_137, edit: 2_240), 0)
    }

    func testDocumentCheckpointsStayPutWhenConversationCrossesStrideBoundary() {
        let end = 130_635
        for count in [130_636, 133_518, 130_657, 262_144] {
            let points = NemoMetalPrefix.boundaries(for: count, documentEnd: end)
            XCTAssertTrue(points.contains(65_536))
            XCTAssertTrue(points.contains(98_304))
            XCTAssertTrue(points.contains(130_560))
            XCTAssertLessThanOrEqual(points.count, 5)
        }
    }

    func testDraftNeedsTheFirstTokenAfterThePrefix() {
        let ids = (0..<8192).map(UInt32.init)
        var prompt = ids.map(Int.init)
        var prefix = NemoMetalPrefix()
        for p in NemoMetalPrefix.boundaries(for: ids.count) { prefix.save(at: p, history: []) }
        func match(_ draft: Bool) -> Int {
            ids.withUnsafeBufferPointer { prefix.match(prompt, previous: $0.baseAddress!, draft: draft) }
        }
        XCTAssertEqual(match(true), 7680)
        prompt[7680] += 1
        XCTAssertEqual(match(true), 7168)
        XCTAssertEqual(match(false), 7680)
        prompt.removeLast(512)
        XCTAssertEqual(match(false), 7168)
        prompt[7100] += 1
        XCTAssertEqual(match(true), 4096)
        prefix.resume(at: 4096, history: [], retaining: [4096])
        XCTAssertEqual(prefix.count, 4096)
        prompt[4095] += 1
        XCTAssertEqual(match(false), 0)
        prefix.resume(at: 0, history: [], retaining: [])
        XCTAssertEqual(prefix.count, 0)
    }

    func testRestoreOnlyLiveDeltaAndConvolutionRows() throws {
        let gpu = try NemoMetalTestGPU()
        for (rows, live) in [(3, 1), (NemoMetalPlan.historyRows, 3)] {
            let width = 16
            let values = (1...rows*width).map(Float.init)
            let buffer = try gpu.buffer(values)
            let ring = NemoMetalRing(buffer: buffer, width: width, rows: rows, live: live)
            for position in stride(from: 512, through: 512*17, by: 512) {
                values.withUnsafeBytes { buffer.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
                let saved = ring.save(at: position)
                XCTAssertEqual(saved.count, width * live * 4)
                memset(buffer.contents(), 0, buffer.length)
                ring.restore(saved, at: position)
                let actual = buffer.contents().assumingMemoryBound(to: Float.self)
                let start = (position - live) % rows
                for i in values.indices {
                    let kept = (start..<start+live).contains(i/width)
                    XCTAssertEqual(actual[i], kept ? values[i] : 0)
                }
            }
        }
    }

    func testInstalledResumeMatchesColdLogitsAcrossPageChanges() throws {
        let env = ProcessInfo.processInfo.environment
        guard let path = env["MERERUN_NEMOCHONK_CHECKPOINT_ROOT"], env["MERERUN_TEST_NEMOCHONK_METAL"] == "1" else {
            throw XCTSkip("Enable the installed NemoChonk Metal tests for prefix comparisons.")
        }
        let decoder = try NemoMetalDecoder(root: URL(fileURLWithPath: path), draft: true)
        var prompt = (0..<8190).map { 1000 + ($0*73 % 14000) }
        func output(_ cache: Bool, _ limit: Int, _ draft: Bool = true) throws -> [[Float]] {
            let logits = try decoder.prefill(prompt, limit: limit, speculate: draft, reusePrefix: cache)
            var result = [logits.asArray(Float.self)]
            for id in [1051, 9432, 4311] { result.append(try decoder.step(id).asArray(Float.self)) }
            return result
        }
        let expected = try output(false, 16_384)
        XCTAssertEqual(decoder.cachedTokens, 0)
        let cold = try output(true, 16_384)
        XCTAssertEqual(decoder.reusedTokens, 0)
        XCTAssertTrue(cold == expected)
        prompt[7680] += 1
        prompt.removeLast(12)
        let shorter = try output(true, 8192)
        XCTAssertEqual(decoder.reusedTokens, 7168)
        let longer = try output(true, 16_384)
        XCTAssertEqual(decoder.reusedTokens, 7680)
        XCTAssertTrue(shorter == longer)
        XCTAssertTrue(try output(false, 16_384) == shorter)
        let direct = try output(true, 8192, false)
        let resumed = try output(true, 8192, false)
        XCTAssertEqual(decoder.reusedTokens, 7680)
        XCTAssertTrue(resumed == direct)
        _ = try output(true, 8192)
        XCTAssertEqual(decoder.reusedTokens, 0)
    }
}
#endif
