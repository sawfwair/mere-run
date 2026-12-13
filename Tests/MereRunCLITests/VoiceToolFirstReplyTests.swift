import MereRunCore
import XCTest
@testable import MereRunCLI

final class VoiceToolFirstReplyTests: XCTestCase {
    private let tools = [OpenAIChatTool(function: .init(name: "order_item", parameters: .object([
        "type": .string("object"),
        "properties": .object(["quantity": .object(["type": .string("integer"), "minimum": .number(1)])]),
        "required": .array([.string("quantity")]),
        "additionalProperties": .bool(false),
    ])))]

    private func response(_ text: String) -> VoiceRouteClient.Reply {
        .init(answer: text, finishReason: "stop", seconds: 0.1, toolCalls: nil)
    }

    func testStructuredClarificationCanTurnIntoDraftAndConfirm() async throws {
        var requests = 0
        let first = VoiceToolSession(firstReply: .structured)
        let clarification = try await first.respond(transcript: "Order some.", turn: 0, priorReply: nil, tools: tools) { _ in
            requests += 1
            return self.response(#"{"decision":"clarify","text":"How many?"}"#)
        }
        XCTAssertEqual(clarification.status, .needsClarification)
        XCTAssertEqual(clarification.reply.answer, "How many?")
        XCTAssertNil(clarification.state.pending)

        let stage = try await clarification.state.respond(
            transcript: "Two.", turn: 1, priorReply: clarification.reply.answer, tools: tools
        ) { _ in
            requests += 1
            return self.response(#"{"decision":"draft_tool","calls":[{"name":"order_item","arguments":{"quantity":2}}]}"#)
        }
        let state = try JSONDecoder().decode(VoiceToolSession.self, from: JSONEncoder().encode(stage.state))
        XCTAssertEqual(stage.status, .awaitingConfirmation)
        XCTAssertEqual(state.firstReply, .structured)
        XCTAssertNil(stage.reply.toolCalls)

        let confirmed = try await state.respond(transcript: "Yes.", turn: 2, priorReply: stage.reply.answer, tools: tools) { _ in
            XCTFail("Confirmation must use the saved draft")
            return self.response("")
        }
        XCTAssertEqual(requests, 2)
        XCTAssertEqual(confirmed.modelRequests, 0)
        XCTAssertEqual(confirmed.reply.toolCalls?.first?.function?.arguments, #"{"quantity":2}"#)
        XCTAssertEqual(confirmed.state.firstReply, .structured)
    }

    func testStructuredAnswerExposesOnlyText() async throws {
        let outcome = try await VoiceToolSession(firstReply: .structured).respond(
            transcript: "How does ordering work?", turn: 0, priorReply: nil, tools: tools
        ) { _ in self.response(#"{"decision":"answer","text":"Choose an item."}"#) }
        XCTAssertEqual(outcome.status, .answered)
        XCTAssertEqual(outcome.reply.answer, "Choose an item.")
        XCTAssertNil(outcome.state.pending)
        XCTAssertNil(outcome.reply.toolCalls)
    }

    func testInvalidOutputCannotCreateDraftOrRetry() async throws {
        for text in [
            #"{"decision":"answer","text":"Done","calls":[]}"#,
            #"{"decision":"draft_tool","calls":[]}"#,
            #"{"decision":"draft_tool","calls":[{"name":"order_item","arguments":{"quantity":"two"}}]}"#,
            #"{"decision":"draft_tool","calls":[{"name":"wrong_tool","arguments":{"quantity":2}}]}"#,
            "This isn't JSON.",
        ] {
            var requests = 0
            let outcome = try await VoiceToolSession(firstReply: .structured).respond(
                transcript: "Order two.", turn: 0, priorReply: nil, tools: tools
            ) { _ in
                requests += 1
                return self.response(text)
            }
            XCTAssertEqual(requests, 1)
            XCTAssertEqual(outcome.status, .invalidDraft)
            XCTAssertNil(outcome.state.pending)
            XCTAssertNil(outcome.reply.toolCalls)
        }
    }
}
