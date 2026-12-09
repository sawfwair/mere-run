import ArgumentParser
import Foundation
import MediaIO
import MereRunCore

struct VisionWatch: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "watch",
        abstract: "Watch a local video with MIRAGE and stream timestamped replies as JSON Lines."
    )

    @Argument(help: "Path to the input video.")
    var video: String

    @Option(name: [.customShort("m"), .long], help: "Local Kyutai MIRAGE Qwen3.5 checkpoint directory.")
    var model: String

    @Option(help: "User question or instruction to send during the video.")
    var prompt: String

    @Option(help: "Whole second at which to send the prompt. Defaults to the start, or the last frame with --force-reply.")
    var at: Int?

    @Flag(help: "Disallow silence on the frame that receives the prompt.")
    var forceReply = false

    @Option(help: "Maximum generated tokens per frame, including structural tokens.")
    var maxNewTokens = 64

    @Option(help: "Add this bias to the model's speak logit.")
    var speakBias: Float = 0

    func validate() throws {
        guard !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw ValidationError("--prompt must contain text.")
        }
        guard at.map({ $0 >= 0 }) ?? true else {
            throw ValidationError("--at must be greater than or equal to zero.")
        }
        guard maxNewTokens > 0, speakBias.isFinite else {
            throw ValidationError("--max-new-tokens must be positive and --speak-bias must be finite.")
        }
    }

    func run() async throws {
        #if os(macOS)
        let frames = try await AppleVideoSecondFrames(url: URL(fileURLWithPath: video))
        let promptSecond = at ?? (forceReply ? frames.count - 1 : 0)
        guard promptSecond < frames.count else { throw ValidationError("--at is outside the video timeline.") }

        try MLXBundleSupport.ensureAvailable(quiet: false)
        let session = try MirageSession(checkpointURL: URL(fileURLWithPath: model, isDirectory: true))
        let encoder = JSONEncoder()
        for second in 0..<frames.count {
            try Task.checkCancellation()
            let frame = try await frames.frame(at: second)
            let text = try session.observe(
                frame, at: Double(second), userMessage: second == promptSecond ? prompt : nil,
                maxNewTokens: maxNewTokens, speakBias: speakBias, forceReply: forceReply && second == promptSecond
            )
            if !text.isEmpty {
                let line = try encoder.encode(Reply(seconds: second, text: text))
                try FileHandle.standardOutput.write(contentsOf: line + Data([0x0A]))
            }
        }
        #else
        throw ValidationError("vision watch requires AVFoundation on macOS.")
        #endif
    }

    private struct Reply: Encodable {
        let seconds: Int
        let text: String
    }
}
