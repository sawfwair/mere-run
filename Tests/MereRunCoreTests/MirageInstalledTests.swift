import Foundation
import MediaIO
import MereRunMLXTestSupport
import XCTest
@testable import MereRunCore

final class MirageInstalledTests: MLXTestCase {
    func testOriginalCheckpointAcrossFrames() throws {
        guard let path = ProcessInfo.processInfo.environment["MERERUN_MIRAGE_CHECKPOINT"] else {
            throw XCTSkip("Set MERERUN_MIRAGE_CHECKPOINT to a local Kyutai MIRAGE Qwen3.5 checkpoint.")
        }
        let session = try MirageSession(checkpointURL: URL(fileURLWithPath: path))
        let blue = try frame(red: 0, blue: 255)
        let red = try frame(red: 255, blue: 0)
        let initial = try session.observe(blue, at: 0)
        let reply = try session.observe(
            red, at: 1, userMessage: "What color is the screen now? Reply with just the color.",
            maxNewTokens: 16, forceReply: true
        )
        XCTAssertTrue(initial.isEmpty)
        XCTAssertTrue(reply.localizedCaseInsensitiveContains("red"), "MIRAGE replied: \(reply)")
    }

    func testFourBCheckpointAlertsThenAnswersAboutEarlierFrames() throws {
        guard let path = ProcessInfo.processInfo.environment["MERERUN_MIRAGE_4B_CHECKPOINT"] else {
            throw XCTSkip("Set MERERUN_MIRAGE_4B_CHECKPOINT to the local Kyutai MIRAGE Qwen3.5-4B checkpoint.")
        }
        let checkpoint = URL(fileURLWithPath: path, isDirectory: true)
        let config = try MirageSession.loadConfiguration(from: checkpoint)
        XCTAssertEqual(config.qwen.textConfig.hiddenSize, 2560)

        let session = try MirageSession(checkpointURL: checkpoint)
        let blue = try frame(red: 0, blue: 255)
        let red = try frame(red: 255, blue: 0)
        let initial = try session.observe(
            blue, at: 0, userMessage: "When the screen turns red, say exactly RED.", maxNewTokens: 16
        )
        let waiting = try session.observe(blue, at: 1, maxNewTokens: 16)
        let alert = try session.observe(red, at: 2, maxNewTokens: 16)
        let earlierColor = try session.observe(
            red, at: 3, userMessage: "What color was the screen at the start? Reply with just the color.",
            maxNewTokens: 16, forceReply: true
        )

        XCTAssertTrue(initial.isEmpty, "MIRAGE replied before the event: \(initial)")
        XCTAssertTrue(waiting.isEmpty, "MIRAGE replied before the event: \(waiting)")
        XCTAssertTrue(alert.localizedCaseInsensitiveContains("red"), "MIRAGE replied on the event: \(alert)")
        XCTAssertTrue(earlierColor.localizedCaseInsensitiveContains("blue"), "MIRAGE recalled: \(earlierColor)")
    }

    private func frame(red: UInt8, blue: UInt8) throws -> MediaImage {
        let pixel: [UInt8] = [red, 0, blue, 255]
        let rgba = (0..<(192 * 128)).flatMap { _ in pixel }
        return try MediaImage(width: 192, height: 128, rgba8: rgba)
    }
}
