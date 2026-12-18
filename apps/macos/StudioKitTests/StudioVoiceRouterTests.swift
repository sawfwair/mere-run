import Foundation
@testable import StudioKit
import XCTest

final class StudioVoiceRouterTests: XCTestCase {
    func testVoiceRouterTaskNavigationAndArchetypeRegistration() {
        XCTAssertEqual(StudioTask.chatVoiceRouter.domain, .chat)
        XCTAssertEqual(StudioTask.chatVoiceRouter.title, "Voice Router")
        XCTAssertEqual(StudioTask.chatVoiceRouter.archetype, .session)
        XCTAssertTrue(StudioDomain.chat.tasks.contains(.chatVoiceRouter))
        XCTAssertNil(StudioTask.chatVoiceRouter.mode)
        XCTAssertFalse(StudioTask.chatVoiceRouter.isPromptTask)
    }

    func testCommandArgumentsIncludeConfiguredSpeechRouteFlags() {
        var settings = StudioVoiceRouterSettings()
        settings.compactEndpoint = "http://127.0.0.1:18975"
        settings.fallbackEndpoint = "http://127.0.0.1:18971"
        settings.compactModel = "text-chat-gemma4-turbo"
        settings.attachAudio = true
        settings.verifyBystanders = true
        settings.releaseTranscription = true
        settings.maxTokens = 768
        settings.timeout = 120

        let args = StudioVoiceRouterCommand.arguments(manifestPath: "/tmp/session.json", settings: settings)
        XCTAssertEqual(args, [
            "speech", "route", "/tmp/session.json",
            "--compact-endpoint", "http://127.0.0.1:18975",
            "--fallback-endpoint", "http://127.0.0.1:18971",
            "--compact-model", "text-chat-gemma4-turbo",
            "--max-tokens", "768",
            "--timeout", "120",
            "--attach-audio",
            "--verify-bystanders",
            "--release-transcription",
        ])
    }

    func testManifestEncodingAndOutputDecodingRoundTrip() throws {
        let manifest = StudioVoiceRouteManifest(
            turns: [
                .init(audio: "/tmp/turn1.wav", assistantText: "Sure, what date?", includeAssistantEntry: true),
                .init(audio: "/tmp/turn2.wav", assistantText: nil, includeAssistantEntry: true),
                .init(audio: "/tmp/turn3.wav"),
            ]
        )
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let data = try encoder.encode(manifest)
        let text = String(decoding: data, as: UTF8.self)
        XCTAssertFalse(text.contains("compact_model"), "Conversational manifests must pass compact model via --compact-model, not manifest compact_model.")
        XCTAssertTrue(text.contains("\"assistant_text\":\"Sure, what date?\""))
        XCTAssertTrue(text.contains("\"assistant_text\":null"))
        XCTAssertTrue(text.contains("{\"audio\":\"\\/tmp\\/turn3.wav\"}") || text.contains("{\"audio\":\"/tmp/turn3.wav\"}"))

        let stdout = """
        {
          "route": "small",
          "reason": "ordinary_turn",
          "fallback_requests": 0,
          "transcripts": ["Set a timer", "Actually make it 5 minutes"],
          "acoustic_notes": [null, "[Acoustic note: background=microwave oven]"],
          "reply": {
            "answer": "Timer set for 5 minutes.",
            "finish_reason": "stop",
            "seconds": 0.92
          },
          "transcription_seconds": 0.18,
          "detection_seconds": 0.04,
          "total_seconds": 1.14
        }
        """
        let decoded = try JSONDecoder().decode(StudioVoiceRouteOutput.self, from: Data(stdout.utf8))
        XCTAssertEqual(decoded.route, "small")
        XCTAssertEqual(decoded.reply.answer, "Timer set for 5 minutes.")
        XCTAssertEqual(decoded.acousticNotes?.last ?? nil, "[Acoustic note: background=microwave oven]")
        XCTAssertEqual(decoded.totalSeconds, 1.14, accuracy: 0.001)
    }

    @MainActor
    func testSessionSubmitBuildsCumulativeManifestAndPersistsTurns() async throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("studio-voice-router-tests-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }
        let store = StudioVoiceSessionStore(rootDirectory: tempDir)

        actor CallRecorder {
            var calls: [[String]] = []
            func append(_ args: [String]) { calls.append(args) }
            func all() -> [[String]] { calls }
        }
        let recorder = CallRecorder()

        let session = StudioVoiceRouterSession(
            controller: nil,
            store: store,
            routeRunner: { args, _ in
                await recorder.append(args)
                let callCount = await recorder.all().count
                let json: String
                if callCount == 1 {
                    json = """
                    {
                      "route": "small",
                      "reason": "ordinary_turn",
                      "fallback_requests": 0,
                      "transcripts": ["What is the microwave beeping about?"],
                      "acoustic_notes": ["[Acoustic note: background=microwave oven]"],
                      "reply": {"answer": "Sounds like your microwave finished!", "finish_reason": "stop", "seconds": 0.8},
                      "transcription_seconds": 0.15,
                      "detection_seconds": 0.02,
                      "total_seconds": 0.97
                    }
                    """
                } else {
                    json = """
                    {
                      "route": "sov",
                      "reason": "fallback_requested",
                      "fallback_requests": 1,
                      "transcripts": ["What is the microwave beeping about?", "Can you check the tone again?"],
                      "acoustic_notes": [null, null],
                      "reply": {"answer": "Escalated answer from SOV Mixed.", "finish_reason": "stop", "seconds": 3.2},
                      "transcription_seconds": 0.16,
                      "detection_seconds": 0.05,
                      "total_seconds": 3.41
                    }
                    """
                }
                return StudioVoiceRouteExecutionResult(exitCode: 0, stdout: Data(json.utf8), stderr: "")
            }
        )
        session.settings.speakReplies = false

        await session.submitAudioFile(URL(fileURLWithPath: "/tmp/t1.wav"))
        XCTAssertEqual(session.phase, .idle)
        XCTAssertEqual(session.document.turns.count, 1)
        XCTAssertEqual(session.document.turns[0].route, .compact)
        XCTAssertEqual(session.document.turns[0].acousticNote, "[Acoustic note: background=microwave oven]")
        XCTAssertEqual(session.document.title, "What is the microwave beeping about?")

        await session.submitAudioFile(URL(fileURLWithPath: "/tmp/t2.wav"))
        XCTAssertEqual(session.document.turns.count, 2)
        XCTAssertEqual(session.document.turns[1].route, .fallback)
        XCTAssertEqual(session.document.turns[1].reply, "Escalated answer from SOV Mixed.")

        let persisted = store.loadAll()
        XCTAssertEqual(persisted.count, 1)
        XCTAssertEqual(persisted[0].turns.count, 2)
    }
}
