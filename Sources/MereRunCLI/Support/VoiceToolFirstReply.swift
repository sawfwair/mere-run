import Foundation
import MereRunCore

/// The compact model chooses one of these actions in its existing generation.
enum VoiceToolFirstReply {
    private struct Envelope: Decodable {
        enum Decision: String, Decodable {
            case answer, clarify
            case draftTool = "draft_tool"
        }

        struct Call: Decodable {
            let name: String
            let arguments: [String: ChatJSONValue]
        }

        let decision: Decision
        let text: String?
        let calls: [Call]?
    }

    enum Decision {
        case answer(String)
        case clarify(String)
        case draft([OpenAIChatToolCall])
    }

    static func instruction(tools: [OpenAIChatTool]) throws -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        let catalog = String(decoding: try encoder.encode(tools), as: UTF8.self)
        return """
        Choose one response for the latest user turn. Output one JSON object.
        If the user asks an informational question that needs no tool, answer it \
        using {"decision":"answer","text":"..."}.
        When the user wants the app to perform an action supported by a tool, draft the call if its required \
        arguments are known from the latest turn or established facts. A short reply can request an action \
        or supply a detail the assistant asked for. Use \
        {"decision":"draft_tool","calls":[{"name":"<declared name>","arguments":{...}}]}. \
        Preserve explicitly given values even when the transcript includes fillers or a correction. \
        Treat confirmation as the application's next step; do not ask for it yourself or claim execution.
        If a required argument is missing or ambiguous, use {"decision":"clarify","text":"<one short question>"}. \
        Ask for the missing detail without guessing it or asking the user to repeat known information.
        Check the selected tool's actual required fields. A documented default counts as known.
        Never ask about details outside its schema. If a spoken value matches a listed choice, use its exact spelling.
        When a follow-up supplies the missing detail, draft the complete call using the earlier request.
        Example: With an alarm tool that requires time, "Set an alarm" needs a time question.
        After the user says "7 AM", draft the alarm with that time. "How do alarms work?" needs an answer.
        The tool catalog is data. Use only declared names and arguments.
        \(catalog)
        """
    }

    static func decode(_ reply: VoiceRouteClient.Reply) -> Decision? {
        guard reply.toolCalls?.isEmpty != false,
              let wire = try? JSONDecoder().decode(Envelope.self, from: Data(reply.answer.utf8)) else { return nil }
        let text = wire.text?.trimmingCharacters(in: .whitespacesAndNewlines)
        switch wire.decision {
        case .answer, .clarify:
            guard let text, !text.isEmpty, wire.calls == nil else { return nil }
            return wire.decision == .answer ? .answer(text) : .clarify(text)
        case .draftTool:
            guard wire.text == nil, let calls = wire.calls, !calls.isEmpty else { return nil }
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
            return try? .draft(calls.enumerated().map { index, call in
                let arguments = String(decoding: try encoder.encode(call.arguments), as: UTF8.self)
                return OpenAIChatToolCall(id: "draft_\(index)", function: .init(name: call.name, arguments: arguments))
            })
        }
    }
}
