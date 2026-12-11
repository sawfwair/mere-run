import XCTest
@testable import MereRunCLI

final class ACEMusicCommandTests: XCTestCase {
    func testLocalCheckpointCommandParsesAndCatalogExposesIt() throws {
        let args = ["Jazz", "--model", "checkpoint", "--output", "song.wav",
                    "--duration", "30", "--seed", "42", "--accept-model-license"]
        let command = try MusicACE.parse(args)
        XCTAssertEqual(command.duration, 30)
        XCTAssertEqual(command.seed, 42)
        XCTAssertNoThrow(try CLICapabilityGate.check(arguments: ["mere.run", "music", "ace"] + args))
    }

    func testInvalidRequestsFailBeforeCheckpointLoading() {
        let base = ["Jazz", "--model", "checkpoint", "--output", "song.wav"]
        XCTAssertThrowsError(try MusicACE.parse(base))
        XCTAssertThrowsError(try MusicACE.parse(base + ["--accept-model-license", "--duration", "nan"]))
        XCTAssertThrowsError(try MusicACE.parse(base + ["--accept-model-license", "--lyrics-file", "./song.wav"]))
        XCTAssertThrowsError(try MusicACE.parse(["Jazz", "-m", "checkpoint", "-o", "song.ogg", "--accept-model-license"]))
    }
}

extension ACEMusicCommandTests {
    func testExpandedCommandsAndExamples() throws {
        let args = ["--model", "checkpoint", "--output", "song.flac", "--example", "001",
                    "--draft-tokens", "4", "--draft-text-tokens", "7", "--solver", "euler50", "--accept-model-license"]
        let command = try MusicACE.parse(args)
        XCTAssertEqual(command.draftTokens, 4)
        XCTAssertEqual(command.draftTextTokens, 7)
        XCTAssertEqual(command.solver?.rawValue, "euler50")
        XCTAssertNoThrow(try CLICapabilityGate.check(arguments: ["mere.run", "music", "ace"] + args))
        XCTAssertEqual(try MusicACEExamples.list().count, 200)
        XCTAssertNotNil(try MusicACEExamples.find("001"))
        XCTAssertNoThrow(try MusicACEServe.parse(["-m", "checkpoint", "-o", "jobs", "--accept-model-license"]))
    }

    func testResumeAndRetakeRejectAmbiguousRequests() {
        let base = ["-m", "checkpoint", "-o", "song.wav", "--accept-model-license"]
        XCTAssertNoThrow(try MusicACE.parse(base + ["--session", "session", "--resume"]))
        XCTAssertNoThrow(try MusicACE.parse(base + ["--session", "branch", "--retake", "session", "--at", "3"]))
        XCTAssertThrowsError(try MusicACE.parse(base + ["--resume"]))
        XCTAssertThrowsError(try MusicACE.parse(base + ["--session", "branch", "--retake", "session"]))
        XCTAssertThrowsError(try MusicACE.parse(base + ["Jazz", "--session", "session", "--resume"]))
    }
}
