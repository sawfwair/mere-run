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

    func testTurnDetectorSpeechOnsetSilenceFlushBargeInAndWAVWriter() throws {
        var detector = StudioVoiceTurnDetector(sampleRate: 16_000, silenceTimeoutMs: 400)
        let quietChunk = [Float](repeating: 0.001, count: 1_600) // 100ms
        let speechChunk = [Float](repeating: 0.12, count: 1_600)  // 100ms

        for _ in 0..<3 {
            let res = detector.process(quietChunk)
            XCTAssertTrue(res.events.isEmpty)
        }

        var started = false
        for _ in 0..<3 {
            let res = detector.process(speechChunk)
            if res.events.contains(.speechStarted(bargeIn: false)) {
                started = true
            }
        }
        XCTAssertTrue(started)
        XCTAssertTrue(detector.isHearingSpeech)

        var readySamples: [Float]?
        for _ in 0..<6 {
            let res = detector.process(quietChunk)
            for event in res.events {
                if case .utteranceReady(let samples) = event {
                    readySamples = samples
                }
            }
        }
        let samples = try XCTUnwrap(readySamples)
        XCTAssertGreaterThan(samples.count, 4_000)

        let wavURL = FileManager.default.temporaryDirectory.appendingPathComponent("voice-vad-\(UUID().uuidString).wav")
        defer { try? FileManager.default.removeItem(at: wavURL) }
        try StudioVoiceWAVWriter.writePCM16(samples: samples, sampleRate: 16_000, to: wavURL)
        let wavData = try Data(contentsOf: wavURL)
        XCTAssertEqual(String(decoding: wavData.prefix(4), as: UTF8.self), "RIFF")
        XCTAssertEqual(wavData.count, 44 + samples.count * 2)

        // Echo-safe default: does NOT false-trigger barge-in while speaking unless allowHandsFreeBargeIn is enabled
        detector.isAssistantSpeaking = true
        detector.allowHandsFreeBargeIn = false
        var echoTriggered = false
        for _ in 0..<4 {
            let res = detector.process(speechChunk)
            if !res.events.isEmpty { echoTriggered = true }
        }
        XCTAssertFalse(echoTriggered)

        // With headphones barge-in enabled, louder sustained speech triggers barge-in
        detector.allowHandsFreeBargeIn = true
        var didBargeIn = false
        for _ in 0..<4 {
            let res = detector.process(speechChunk)
            if res.events.contains(.speechStarted(bargeIn: true)) {
                didBargeIn = true
            }
        }
        XCTAssertTrue(didBargeIn)
    }

    func testBuiltInToolExecutionAndWebhookLoopbackGuard() async throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("studio-voice-tools-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        final class TimerCapture: @unchecked Sendable {
            var label: String?
            var seconds: Int?
        }
        let timerCapture = TimerCapture()
        let context = StudioVoiceToolExecutor.Context(
            compactEndpoint: "http://127.0.0.1:8080",
            apiKey: nil,
            notesDirectory: tempDir,
            onStartTimer: { label, seconds in
                timerCapture.label = label
                timerCapture.seconds = seconds
            }
        )

        var tools = StudioVoiceLinkedTool.builtInDefaults()
        tools.append(StudioVoiceLinkedTool(
            name: "remote_hook",
            description: "Should block non-loopback host",
            parametersJSON: #"{"type":"object","properties":{}}"#,
            handler: .localWebhook,
            webhookURL: "https://example.com/hook"
        ))

        let calc = await StudioVoiceToolExecutor.execute(
            call: .init(id: "c1", function: .init(name: "run_calculation", arguments: #"{"expression":"(12 + 8) * 3.5"}"#)),
            tools: tools,
            context: context
        )
        XCTAssertTrue(calc.succeeded)
        XCTAssertTrue(calc.output.contains("70"))

        let badCalc = await StudioVoiceToolExecutor.execute(
            call: .init(id: "c2", function: .init(name: "run_calculation", arguments: #"{"expression":"1 + + ("}"#)),
            tools: tools,
            context: context
        )
        XCTAssertFalse(badCalc.succeeded)

        let timerRes = await StudioVoiceToolExecutor.execute(
            call: .init(id: "c3", function: .init(name: "set_timer", arguments: #"{"duration_seconds":180,"label":"pasta"}"#)),
            tools: tools,
            context: context
        )
        XCTAssertTrue(timerRes.succeeded)
        XCTAssertEqual(timerCapture.label, "pasta")
        XCTAssertEqual(timerCapture.seconds, 180)

        let noteRes = await StudioVoiceToolExecutor.execute(
            call: .init(id: "c4", function: .init(name: "create_note", arguments: #"{"title":"Release Plan","body":"Ship Voice Router"}"#)),
            tools: tools,
            context: context
        )
        XCTAssertTrue(noteRes.succeeded)
        let notePath = try XCTUnwrap(noteRes.artifactPath)
        XCTAssertTrue(FileManager.default.fileExists(atPath: notePath))

        let blockedHook = await StudioVoiceToolExecutor.execute(
            call: .init(id: "c5", function: .init(name: "remote_hook", arguments: "{}")),
            tools: tools,
            context: context
        )
        XCTAssertFalse(blockedHook.succeeded)
        XCTAssertTrue(blockedHook.output.contains("localhost"))
    }

    @MainActor
    func testSessionToolLifecycleStagesConfirmsExecutesAndDeduplicates() async throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("studio-voice-router-tests-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }
        let store = StudioVoiceSessionStore(rootDirectory: tempDir)

        actor CallRecorder {
            var count = 0
            func next() -> Int { count += 1; return count }
        }
        let recorder = CallRecorder()

        let session = StudioVoiceRouterSession(
            controller: nil,
            store: store,
            routeRunner: { _, _ in
                let callNumber = await recorder.next()
                let json: String
                if callNumber == 1 {
                    json = """
                    {
                      "route": "small",
                      "reason": "awaiting_confirmation",
                      "fallback_requests": 0,
                      "model_requests": 1,
                      "tool_session_status": "awaiting_confirmation",
                      "tool_session": {
                        "first_reply": "native",
                        "pending": {
                          "offered_after_turn": 0,
                          "calls": [
                            {
                              "id": "call_timer_01",
                              "type": "function",
                              "function": {
                                "name": "set_timer",
                                "arguments": "{\\"duration_seconds\\":180,\\"label\\":\\"pasta\\"}"
                              }
                            }
                          ]
                        }
                      },
                      "transcripts": ["Set a 3 minute timer for pasta"],
                      "reply": {
                        "answer": "Please confirm set timer {\\"duration_seconds\\":180,\\"label\\":\\"pasta\\"}.",
                        "finish_reason": "stop",
                        "seconds": 0.65
                      },
                      "transcription_seconds": 0.14,
                      "detection_seconds": 0.0,
                      "total_seconds": 0.79
                    }
                    """
                } else {
                    json = """
                    {
                      "route": "small",
                      "reason": "confirmed",
                      "fallback_requests": 0,
                      "model_requests": 0,
                      "tool_session_status": "confirmed",
                      "tool_session": {"first_reply": "native"},
                      "transcripts": ["Set a 3 minute timer for pasta", "Yes"],
                      "reply": {
                        "answer": "The request is confirmed.",
                        "finish_reason": "tool_calls",
                        "seconds": 0.0,
                        "tool_calls": [
                          {
                            "id": "call_timer_01",
                            "type": "function",
                            "function": {
                              "name": "set_timer",
                              "arguments": "{\\"duration_seconds\\":180,\\"label\\":\\"pasta\\"}"
                            }
                          }
                        ]
                      },
                      "transcription_seconds": 0.11,
                      "detection_seconds": 0.0,
                      "total_seconds": 0.11
                    }
                    """
                }
                return StudioVoiceRouteExecutionResult(exitCode: 0, stdout: Data(json.utf8), stderr: "")
            }
        )
        session.settings.speechMode = .muted
        session.settings.toolMode = .safeConfirm

        await session.submitAudioFile(URL(fileURLWithPath: "/tmp/t1.wav"))
        XCTAssertEqual(session.phase, .idle)
        XCTAssertEqual(session.document.turns.count, 1)
        XCTAssertEqual(session.document.turns[0].toolSessionStatus, "awaiting_confirmation")
        XCTAssertEqual(session.pendingAction?.calls.count, 1)
        XCTAssertTrue(session.activeTimers.isEmpty)

        await session.submitAudioFile(URL(fileURLWithPath: "/tmp/t2.wav"))
        XCTAssertEqual(session.document.turns.count, 2)
        XCTAssertEqual(session.document.turns[1].modelRequests, 0)
        XCTAssertEqual(session.document.turns[1].toolExecutions.count, 1)
        XCTAssertTrue(session.document.turns[1].toolExecutions[0].succeeded)
        XCTAssertEqual(session.activeTimers.count, 1)
        XCTAssertEqual(session.activeTimers[0].label, "pasta")
        XCTAssertNil(session.pendingAction)
        XCTAssertEqual(session.document.executedCallIDs, ["call_timer_01"])

        session.cancelTimer(id: session.activeTimers[0].id)
        let persisted = store.loadAll()
        XCTAssertEqual(persisted.count, 1)
        XCTAssertEqual(persisted[0].turns.count, 2)
    }
}
