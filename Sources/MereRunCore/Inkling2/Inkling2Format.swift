import Foundation

/// The two Mini checkpoints share a decoder, but only the post-trained one speaks the chat protocol.
enum Inkling2Format {
    case base
    case chat(Inkling2ChatTemplate)

    static func load(root: URL, modelType: String, eosTokenID: Int) throws -> Self {
        if Inkling2Resources.isMiniBase(modelType: modelType, eosTokenID: eosTokenID) { return .base }
        let source = try String(contentsOf: root.appendingPathComponent("chat_template.jinja"), encoding: .utf8)
        return .chat(try Inkling2ChatTemplate(source: source))
    }

    var usesChatProtocol: Bool {
        if case .chat = self { return true }
        return false
    }

    static func basePrompt(_ request: ChatRequest) throws -> String {
        guard request.messages.count == 1, let message = request.messages.first, message.role == .user,
              message.reasoningContent == nil, message.toolCalls?.isEmpty != false, message.toolCallID == nil else {
            throw ChatRequestIssue("messages", "Inkling 2 Mini Base expects a single user prompt without conversation history")
        }
        guard request.tools?.isEmpty != false, request.toolChoice == .auto, request.toolSearch == nil,
              request.reasoningEffort == nil, request.lora == nil, !request.requiresJSON, request.outputConstraint == nil else {
            throw ChatRequestIssue("request", "Inkling 2 Mini Base accepts raw completions without tools, reasoning, chat adapters or structured output")
        }
        if let context = request.maxContextTokens, context > Inkling2Resources.miniBaseMaximumContextLength {
            throw ChatRequestIssue("context-size", "Inkling 2 Mini Base supports up to 524288 tokens")
        }
        let image = "<|unused_200054|>"
        if let blocks = message.contentBlocks {
            return try blocks.map { block in
                switch block {
                case .text(let text): return text
                case .image: return image
                default: throw ChatRequestIssue("messages", "Inkling 2 Mini Base accepts only text and images")
                }
            }.joined()
        }
        return message.imageUrl == nil ? message.content : image + message.content
    }

    func render(_ request: ChatRequest) throws -> String {
        switch self {
        case .base: return try Self.basePrompt(request)
        case .chat(let template):
            return try template.render(messages: request.messages, tools: request.tools, effort: request.reasoningEffort ?? 0.9)
        }
    }

    func eosTokens(configured: Int, endSampling: Int?) -> Set<Int> {
        if usesChatProtocol, let endSampling { return [configured, endSampling] }
        return [configured]
    }

    func parse(_ raw: String, request: ChatRequest) -> InklingParsedOutput {
        switch self {
        case .base: return InklingParsedOutput(visible: raw, reasoning: nil, toolCalls: [])
        case .chat: return Inkling2OutputParser.parse(raw, tools: request.tools ?? [], parallel: request.parallelToolCalls)
        }
    }

    func trimming(_ text: String, sequences: [String]) -> (text: String, matchedSequence: String?) {
        if usesChatProtocol { return TextGenerationStopSequences.trimming(text, sequences: sequences) }
        // Whitespace at a continuation boundary belongs to the generated text.
        guard let match = TextGenerationStopSequences.firstMatch(in: text, sequences: sequences) else { return (text, nil) }
        return (String(text[..<match.range.lowerBound]), match.sequence)
    }
}
