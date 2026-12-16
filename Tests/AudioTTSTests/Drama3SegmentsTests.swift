import AudioCore
@testable import AudioTTS
import XCTest

final class Drama3SegmentsTests: XCTestCase {
    private let request = TTSRequest(text: String(repeating: "A simple test sentence. ", count: 25),
                                     seed: 42, outputURL: URL(fileURLWithPath: "/tmp/test.wav"))

    func testShortScriptUnchangedAndLongScriptKeepsSpeakerAndEvents() {
        let short = "  <|speaker:1|> [laughs] Hi! "
        XCTAssertEqual(Drama3Segments.split(short), [short])
        let script = "<|speaker:1|> Hello there. [laughs] Fine! <|speaker:15|> Good morning. Goodbye now."
        XCTAssertEqual(Drama3Segments.split(script, budget: 29), [
            "<|speaker:1|> Hello there.", "<|speaker:1|> [laughs] Fine!",
            "<|speaker:15|> Good morning. Goodbye now."
        ])
        let speech = "<|speaker:3|> " + String(repeating: "再见。", count: 60)
        let parts = Drama3Segments.split(speech)
        XCTAssertGreaterThan(parts.count, 1)
        XCTAssertTrue(parts.allSatisfy { $0.hasPrefix("<|speaker:3|> ") && $0.hasSuffix("。") })
        XCTAssertEqual(parts.map { $0.dropFirst("<|speaker:3|> ".count) }.joined(), String(speech.dropFirst("<|speaker:3|> ".count)))
    }

    func testFallbacksDoNotLoseWordsOrSplitGraphemes() {
        XCTAssertEqual(Drama3Segments.split("just some more words", budget: 11), ["just some", "more words"])
        let unbroken = String(repeating: "👩🏽‍💻", count: 100)
        let parts = Drama3Segments.split(unbroken)
        XCTAssertGreaterThan(parts.count, 1)
        XCTAssertEqual(parts.joined(), unbroken)
        XCTAssertTrue(parts.allSatisfy { $0.utf8.count <= 220 })
    }

    func testBatchReleasesModelBeforeDecodingAndJoinsInOrder() throws {
        var released = false
        var offsets: [Int] = []
        let audio = try Drama3Segments.render(request, generate: { part, offset in
            XCTAssertFalse(released)
            XCTAssertEqual(part.seed, 42 + UInt64(offset))
            offsets.append(offset)
            return .init(codes: [[Int32(offset)]], emittedSamples: 0)
        }, prepareDecoder: { count in
            XCTAssertEqual(count, offsets.count)
            released = true
        }, decode: { codes in
            XCTAssertTrue(released)
            return [Float(codes[0][0])]
        }, emit: nil)
        XCTAssertGreaterThan(offsets.count, 1)
        XCTAssertEqual(audio, (0..<offsets.count).map(Float.init))
    }

    func testStreamingFlushesOnlyEachUnsentTailBeforeNextSegment() throws {
        var received: [Float] = []
        let audio = try Drama3Segments.render(request, generate: { _, offset in
            XCTAssertEqual(received.count, offset * 2)
            received.append(Float(offset))
            return .init(codes: [[Int32(offset)]], emittedSamples: 1)
        }, prepareDecoder: { _ in XCTFail("Streaming keeps the codec loaded") },
        decode: { [Float($0[0][0]), -1] }, emit: { received += $0 })
        XCTAssertGreaterThan(received.count, 2)
        XCTAssertEqual(audio, received)
    }

    func testFailedGenerationDoesNotDecodePartialBatch() {
        enum Failure: Error { case limit }
        XCTAssertThrowsError(try Drama3Segments.render(request, generate: { _, offset in
            if offset > 0 { throw Failure.limit }
            return .init(codes: [[0]], emittedSamples: 0)
        }, prepareDecoder: { _ in XCTFail() }, decode: { _ in XCTFail(); return [] }, emit: nil))
    }
}
