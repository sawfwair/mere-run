import MereRunCore
import XCTest
@testable import MereRunCLI

final class VoiceToolSessionTests: XCTestCase {
    private let tools = [OpenAIChatTool(function: .init(name: "set_reminder", parameters: .object([
        "type": .string("object"),
        "properties": .object(["time": .object(["type": .string("string")])]),
        "required": .array([.string("time")]),
        "additionalProperties": .bool(false),
    ])))]

    private func proposal(_ time: String) -> VoiceRouteClient.Reply {
        let call = OpenAIChatToolCall(id: "proposal", function: .init(
            name: "set_reminder", arguments: #"{"time":"\#(time)"}"#
        ))
        return .init(answer: "", finishReason: "tool_calls", seconds: 0, toolCalls: [call])
    }

    func testDraftRoundTripReleasesExactCallWithoutGenerating() async throws {
        let staged = try await VoiceToolSession().respond(
            transcript: "Remind me at nine.", turn: 0, priorReply: nil, tools: tools
        ) { _ in self.proposal("09:00") }
        let encoded = try JSONEncoder().encode(staged.state)
        let state = try JSONDecoder().decode(VoiceToolSession.self, from: encoded)
        let pending = try XCTUnwrap(state.pending)
        XCTAssertNil(staged.reply.toolCalls)
        XCTAssertEqual(staged.modelRequests, 1)

        let yes = try await state.respond(transcript: "Yes, please.", turn: 1, priorReply: staged.reply.answer, tools: tools) { _ in
            XCTFail("A bound confirmation doesn't call Gemma")
            return self.proposal("12:00")
        }
        XCTAssertEqual(yes.modelRequests, 0)
        XCTAssertEqual(yes.status, .confirmed)
        XCTAssertEqual(yes.reply.toolCalls, pending.calls)
        XCTAssertNil(yes.state.pending)
    }

    func testConfirmationIsBoundToTheLatestActualQuestionAndCurrentSchema() async throws {
        let staged = try await VoiceToolSession().respond(
            transcript: "Remind me at nine.", turn: 2, priorReply: nil, tools: tools
        ) { _ in self.proposal("09:00") }
        let valid = staged.reply.answer
        for (turn, reply, schemas) in [(3, "Do you want the weather?", tools), (4, valid, tools), (3, valid, [])] {
            let result = try await staged.state.respond(transcript: "Yes.", turn: turn, priorReply: reply, tools: schemas) { _ in
                XCTFail("An unmatched affirmation must not generate or release a draft")
                return self.proposal("12:00")
            }
            XCTAssertEqual(result.status, .noPendingAction)
            XCTAssertNil(result.reply.toolCalls)
            XCTAssertNil(result.state.pending)
        }
    }

    func testCorrectionStagesNewDraftInOnePassAndQuestionCannotReleaseIt() async throws {
        let staged = try await VoiceToolSession().respond(
            transcript: "Remind me at nine.", turn: 0, priorReply: nil, tools: tools
        ) { _ in self.proposal("09:00") }
        var requests = 0
        let revised = try await staged.state.respond(
            transcript: "Yes, but change it to ten.", turn: 1, priorReply: staged.reply.answer, tools: tools
        ) { previous in
            requests += 1
            XCTAssertNotNil(previous)
            return self.proposal("10:00")
        }
        XCTAssertEqual(requests, 1)
        XCTAssertEqual(revised.status, .awaitingConfirmation)
        XCTAssertNil(revised.reply.toolCalls)
        XCTAssertNotEqual(revised.state.pending?.calls, staged.state.pending?.calls)

        let question = try await revised.state.respond(
            transcript: "What is ten in the evening?", turn: 2, priorReply: revised.reply.answer, tools: tools
        ) { previous in
            XCTAssertNil(previous)
            return .init(answer: "Ten p.m.", finishReason: "stop", seconds: 0, toolCalls: nil)
        }
        XCTAssertEqual(question.modelRequests, 1)
        XCTAssertNil(question.state.pending)
        XCTAssertNil(question.reply.toolCalls)
    }

    func testDeclineClearsPendingWithoutGeneration() async throws {
        let staged = try await VoiceToolSession().respond(
            transcript: "Remind me at nine.", turn: 0, priorReply: nil, tools: tools
        ) { _ in self.proposal("09:00") }
        let outcome = try await staged.state.respond(
            transcript: "No, thanks.", turn: 1, priorReply: staged.reply.answer, tools: tools
        ) { _ in
            XCTFail("A decline doesn't call Gemma")
            return self.proposal("12:00")
        }
        XCTAssertEqual(outcome.status, .cancelled)
        XCTAssertNil(outcome.state.pending)
        XCTAssertNil(outcome.reply.toolCalls)
    }

    func testAmbiguousGoRepeatsTheSameDraftWithoutGeneration() async throws {
        let staged = try await VoiceToolSession().respond(
            transcript: "Remind me at nine.", turn: 0, priorReply: nil, tools: tools
        ) { _ in self.proposal("09:00") }
        let repeated = try await staged.state.respond(
            transcript: "Go.", turn: 1, priorReply: staged.reply.answer, tools: tools
        ) { _ in
            XCTFail("An incomplete affirmation must not generate or release a draft")
            return self.proposal("12:00")
        }
        XCTAssertEqual(repeated.status, .awaitingConfirmation)
        XCTAssertEqual(repeated.modelRequests, 0)
        XCTAssertNil(repeated.reply.toolCalls)
        XCTAssertEqual(repeated.state.pending?.calls, staged.state.pending?.calls)
        XCTAssertEqual(repeated.state.pending?.offeredAfterTurn, 1)
        let confirmed = try await repeated.state.respond(
            transcript: "Yes.", turn: 2, priorReply: repeated.reply.answer, tools: tools
        ) { _ in self.proposal("12:00") }
        XCTAssertEqual(confirmed.status, .confirmed)
        XCTAssertEqual(confirmed.reply.toolCalls, staged.state.pending?.calls)
    }

    func testInvalidOrTruncatedProposalCannotBeConfirmed() async throws {
        let invalid = OpenAIChatToolCall(id: "missing_field", function: .init(name: "set_reminder", arguments: "{}"))
        for finish in ["tool_calls", "length"] {
            let outcome = try await VoiceToolSession().respond(
                transcript: "Remind me at nine.", turn: 0, priorReply: nil, tools: tools
            ) { _ in .init(answer: "", finishReason: finish, seconds: 0, toolCalls: [invalid]) }
            XCTAssertEqual(outcome.modelRequests, 1)
            XCTAssertEqual(outcome.status, .invalidDraft)
            XCTAssertNil(outcome.state.pending)
            XCTAssertNil(outcome.reply.toolCalls)
        }
    }

    func testManifestToolSessionDefaultsToNativeAndEnforcesOptInContract() throws {
        let path = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: path) }
        try Data(#"""
        {"turns":[{"audio":"one.wav"}],
         "tools":[{"type":"function","function":{"name":"set_reminder","parameters":{
            "type":"object","properties":{"time":{"type":"string"}},"required":["time"]}}}],
         "tool_session":{}}
        """#.utf8).write(to: path)
        let manifest = try SpeechRoute.Manifest.read(at: path)
        let session = try XCTUnwrap(manifest.toolSession)
        XCTAssertNil(session.firstReply)
        XCTAssertNil(session.pending)

        for invalid in [
            #"{"turns":[{"audio":"one.wav"}],"tool_session":{}}"#,
            #"{"turns":[{"audio":"one.wav"}],"tools":[{"type":"function","function":{"name":"set_reminder"}}],"tool_choice":"required","tool_session":{}}"#,
            #"{"turns":[{"audio":"one.wav"}],"tools":[{"type":"function","function":{"name":"set_reminder"}}],"tool_session":{},"compact_model":"  "}"#,
            #"{"turns":[{"audio":"one.wav"}],"compact_model":"text-chat-gemma4-nano"}"#,
        ] {
            try Data(invalid.utf8).write(to: path)
            XCTAssertThrowsError(try SpeechRoute.Manifest.read(at: path), invalid)
        }
    }

    func testRejectsPlaceholderToolArguments() async throws {
        let tool = OpenAIChatTool(
            type: "function",
            function: OpenAIChatToolFunction(
                name: "compare_specs",
                description: "Compare specs",
                parameters: .object([
                    "type": .string("object"),
                    "properties": .object([
                        "product_ids": .object(["type": .string("array"), "items": .object(["type": .string("string")])]),
                    ]),
                    "required": .array([.string("product_ids")]),
                ])
            )
        )
        let session = VoiceToolSession()
        let outcome = try await session.respond(
            transcript: "Compare X1490 with Ultra Slim S15 Pro.",
            turn: 0,
            priorReply: nil,
            tools: [tool]
        ) { _ in
            VoiceRouteClient.Reply(
                answer: "",
                finishReason: "tool_calls",
                seconds: 0.2,
                toolCalls: [
                    OpenAIChatToolCall(
                        id: "call_1",
                        function: .init(name: "compare_specs", arguments: #"{"product_ids":["X1490","S15_PRO_ID_PLACEHOLDER"]}"#)
                    ),
                ]
            )
        }
        XCTAssertEqual(outcome.status, .invalidDraft)
        XCTAssertNil(outcome.state.pending)
        XCTAssertTrue(VoiceToolSession.containsPlaceholderValue(.string("<user_id>")))
        XCTAssertTrue(VoiceToolSession.containsPlaceholderValue(.string("TBD")))
        XCTAssertFalse(VoiceToolSession.containsPlaceholderValue(.string("Pad Thai")))
    }
}
