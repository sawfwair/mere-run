import XCTest
@testable import MereRunCLI

final class VisionWatchCommandTests: XCTestCase {
    func testParsesTimedForcedReplyThroughRoot() throws {
        let parsed = try MereRunCLI.parseAsRoot([
            "vision", "watch", "video.mp4", "-m", "checkpoint",
            "--prompt", "What happened?", "--at", "3", "--force-reply",
            "--max-new-tokens", "32", "--speak-bias", "0.25",
        ])
        let command = try XCTUnwrap(parsed as? VisionWatch)
        XCTAssertEqual(command.video, "video.mp4")
        XCTAssertEqual(command.model, "checkpoint")
        XCTAssertEqual(command.prompt, "What happened?")
        XCTAssertEqual(command.at, 3)
        XCTAssertTrue(command.forceReply)
        XCTAssertEqual(command.maxNewTokens, 32)
        XCTAssertEqual(command.speakBias, 0.25)
    }

    func testRejectsInvalidFrameAndDecodeParameters() {
        let base = ["video.mp4", "-m", "checkpoint", "--prompt", "Watch for a dog."]
        for options in [["--at", "-1"], ["--max-new-tokens", "0"], ["--speak-bias", "inf"]] {
            XCTAssertThrowsError(try VisionWatch.parse(base + options))
        }
    }
}
