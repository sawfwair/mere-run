import AudioCore
@testable import AudioTTS
import XCTest

final class Drama3SegmentsTests: XCTestCase {
    private let request = TTSRequest(text: "Hello", seed: 42, outputURL: URL(fileURLWithPath: "/tmp/test.wav"))

    func testNativeTextBoundariesAndSpeakerPacking() throws {
        XCTAssertEqual(try Drama3Segments.split("  Hello  world! "), ["  Hello  world! "])
        XCTAssertEqual(try Drama3Segments.split(" \r\n Hello  \n  there.\u{2028} "), ["Hello there."])
        let scene = "A<|speaker:1|>B<|speaker:2|>C<|speaker:1|>D<|speaker:3|>E"
        XCTAssertEqual(try Drama3Segments.split(scene), [
            "<|speaker:0|> A\n<|speaker:1|> B\n<|speaker:2|> C\n<|speaker:1|> D", "<|speaker:3|> E"
        ])
        let speech = "<|speaker:3|>" + String(repeating: "再见。", count: 60)
        XCTAssertEqual(try Drama3Segments.split(speech), [33, 27].map {
            "<|speaker:3|> " + String(repeating: "再见。", count: $0)
        })
        XCTAssertEqual(try Drama3Segments.split(String(repeating: "a", count: 301)).map(\.utf8.count), [300, 1])
    }

    func testProtectedCuesDecimalsAndGraphemes() throws {
        let prefix = String(repeating: "x", count: 295)
        for cue in ["[a long pause]", "<voice tone='low'>long phrase</voice>", "<|special|>"] {
            XCTAssertEqual(try Drama3Segments.split(prefix + cue), [prefix, cue])
        }
        let digits = String(repeating: "x", count: 297) + " 3.14 next"
        XCTAssertEqual(try Drama3Segments.split(digits).last, "3.14 next")
        let unbroken = String(repeating: "👩🏽‍💻", count: 100)
        let parts = try Drama3Segments.split(unbroken)
        XCTAssertGreaterThan(parts.count, 1)
        XCTAssertEqual(parts.joined(), unbroken)
        XCTAssertTrue(parts.allSatisfy { $0.utf8.count <= 300 })
    }

    func testInputCountsUnicodeScalarsAndRejectsSpeakerOnlyScripts() throws {
        XCTAssertNoThrow(try Drama3Segments.split(String(repeating: "字", count: 4096)))
        XCTAssertThrowsError(try Drama3Segments.split(String(repeating: "a\u{0301}", count: 2049)))
        for input in ["<|speaker:1|>   ", "<|speaker:16|> hello", "<|voice|>", ""] {
            XCTAssertThrowsError(try Drama3Segments.split(input))
        }
    }

    func testBatchPinsFirstAndLatestNonemptyTurnThenReleasesModelBeforeDecoding() throws {
        let expected = [[], ["a"], ["a"], ["a", "b"], ["a", "c"]]
        var calls = 0
        var released = false
        let audio = try Drama3Segments.render(request, chunks: ["a", "empty", "b", "c", "d"], streamInterval: nil,
            generate: { part, history, offset, _ in
                XCTAssertFalse(released)
                XCTAssertEqual(history.map(\.transcript), expected[calls])
                XCTAssertEqual(history.map { Int($0.codes[0][0]) }, offset < 2 ? Array(0..<offset) : [0, offset - 1])
                XCTAssertEqual(part.seed, 42 + UInt64(calls))
                calls += 1
                return part.text == "empty" ? [[]] : [[Int32(offset)]]
            }, prepareDecoder: { count in
                XCTAssertEqual(count, 4)
                released = true
            }, decode: { codes in
                XCTAssertTrue(released)
                return [Float(codes[0][0])]
            }, emit: nil)
        XCTAssertEqual(audio.samples, [0, 1, 2, 3])
        XCTAssertEqual(audio.sampleCount, 4)
    }

    func testStreamingEmitsOnlyNewFramesAndFlushesBeforeTheNextTurn() throws {
        var received: [[Float]] = []
        let audio = try Drama3Segments.render(request, chunks: ["a", "b"], streamInterval: 7,
            generate: { _, _, offset, push in
                XCTAssertEqual(received.flatMap { $0 }.count, offset)
                let frames = (offset..<(offset + 10)).map(Int32.init)
                for value in frames { try push([value]) }
                return [frames]
            }, prepareDecoder: { _ in XCTFail("Streaming keeps the codec loaded") },
            decode: { $0[0].map(Float.init) }, emit: { received.append($0) })
        XCTAssertEqual(received.map(\.count), [7, 3, 7, 3])
        XCTAssertEqual(received.flatMap { $0 }, (0..<20).map(Float.init))
        XCTAssertEqual(audio.sampleCount, 20)
        XCTAssertTrue(audio.samples.isEmpty)
    }

    func testFailedOrEmptyGenerationDoesNotDecodePartialBatch() {
        enum Failure: Error { case generation }
        for empty in [true, false] {
            XCTAssertThrowsError(try Drama3Segments.render(request, chunks: ["a", "b"], streamInterval: nil,
                generate: { _, _, offset, _ in
                    if offset > 0 { throw Failure.generation }
                    return empty ? [[]] : [[0]]
                }, prepareDecoder: { _ in XCTFail() }, decode: { _ in XCTFail(); return [] }, emit: nil))
        }
    }
}
