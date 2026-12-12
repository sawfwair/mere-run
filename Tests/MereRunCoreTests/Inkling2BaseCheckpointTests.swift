import Foundation
import MLX
import XCTest
@testable import MereRunCore

final class Inkling2BaseCheckpointTests: XCTestCase {
    func testGreedyContinuationsAndImageLogprobs() async throws {
        let root = try checkpointPath()
        let pictures = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("docs/public/qualification/flux3-klein-native-2026-10-15")
        let generator = Inkling2Generator(prefixKVCacheEnabled: true)
        let question = "Question: What color is the metal top of this camera?\nAnswer: The metal top of the camera is"
        let cases: [(String, String?, String, Int)] = [
            ("The capital of France is", nil, " Paris", 5),
            (question, "camera-512-s42.png", " gold", 191),
            (question, "blue-camera-edit-512-s42.png", " blue", 191),
            ("The largest ocean on Earth is the", nil, " Pacific", 7)
        ]
        for (prompt, filename, continuation, count) in cases {
            let image = filename.map { pictures.appendingPathComponent($0).path }
            let message = ChatMessage(role: .user, content: prompt, imageUrl: image)
            let request = ChatRequest(messages: [message], maxTokens: 3, temperature: 0, logprobCapture: .top(3))
            let reply = try await generator.chat(request, modelPath: root, progressHandler: nil)
            XCTAssertEqual(reply.promptTokens, count)
            XCTAssertTrue(reply.response.hasPrefix(continuation), reply.response)
            let tokens = try XCTUnwrap(reply.logprobs?.tokens)
            XCTAssertEqual(tokens.count, 3)
            XCTAssertTrue(tokens.allSatisfy { $0.rawLogprob.isFinite && $0.rawEntropy.isFinite })
            XCTAssertNoThrow(try JSONEncoder().encode(tokens))
            XCTAssertEqual(reply.cacheReadTokens, 0)
            let repeated = try await generator.chat(request, modelPath: root)
            XCTAssertEqual(repeated.cacheReadTokens, count)
            XCTAssertEqual(repeated.response, reply.response)
            XCTAssertEqual(repeated.logprobs?.tokens?.map(\.rawLogprob), tokens.map(\.rawLogprob))
        }
    }

    func testLongContextRetrieval() async throws {
        let root = try checkpointPath()
        guard let length = ProcessInfo.processInfo.environment["MERERUN_TEST_INKLING2_BASE_CONTEXT"] else {
            throw XCTSkip("Select an exact Mini Base context length for the retrieval run.")
        }
        // Counts use the pinned tokenizer, including the joined newlines before the summary.
        let counts = [8_192: (480, 0), 32_768: (1_925, 10), 131_072: (7_708, 3),
                      262_144: (15_418, 5), 524_288: (30_838, 9)]
        let context = try XCTUnwrap(Int(length))
        let (lines, extra) = try XCTUnwrap(counts[context])
        let line = "The garden had tall trees and a pond. Birds sang in the morning.\n"
        let prompt = "Field notes.\nThe secret color of the lighthouse is gold.\n"
            + String(repeating: line, count: lines) + String(repeating: " trees", count: extra)
            + "\nSummary of the field notes.\nThe secret color of the lighthouse is"
        let request = ChatRequest(messages: [.init(role: .user, content: prompt)], maxTokens: 3, temperature: 0,
                                  maxContextTokens: context, logprobCapture: .tokens)
        let generator = Inkling2Generator(prefixKVCacheEnabled: false)
        let start = Date()
        let reply = try await generator.chat(request, modelPath: root) { event in
            if let message = event.message, message.hasPrefix("Prefilled ") {
                let elapsed = Int(Date().timeIntervalSince(start))
                let active = Memory.activeMemory / 1_048_576, cached = Memory.cacheMemory / 1_048_576
                let stats = "\(message) after \(elapsed)s, MLX active \(active) MiB, cached \(cached) MiB"
                FileHandle.standardError.write(Data((stats + "\n").utf8))
            }
        }
        XCTAssertEqual(reply.promptTokens, context - 2)
        XCTAssertEqual(reply.tokensGenerated, 2)
        XCTAssertEqual(reply.finishReason, .length)
        XCTAssertTrue(reply.response.hasPrefix(" gold"), reply.response)
        let tokens = try XCTUnwrap(reply.logprobs?.tokens)
        XCTAssertEqual(tokens.count, 2)
        XCTAssertTrue(tokens.allSatisfy { $0.rawLogprob.isFinite })
    }

    private func checkpointPath() throws -> String {
        guard let root = ProcessInfo.processInfo.environment["MERERUN_TEST_INKLING2_BASE_CHECKPOINT"] else {
            throw XCTSkip("Set MERERUN_TEST_INKLING2_BASE_CHECKPOINT to the Mini Base checkpoint directory.")
        }
        return root
    }
}
