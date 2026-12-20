import Foundation
import MediaIO
import MLX
import MereRunNemoChonkModel

struct NemoChonkPrompt {
    // The longest text block is usually the document a user asks about
    // across multiple turns. Tekken operates on bytes, so canonical Unicode
    // equivalence is insufficient for a hit.
    struct Document {
        let text: String
        let tokens: [Int]
        let end: Int

        func match(_ input: String, tokenizer: NemoChonkTokenizer) -> [Int]? {
            if text.utf8.elementsEqual(input.utf8) { return tokens }
            return tokenizer.encodeChangedSuffix(input, previous: text, tokens: tokens)
        }
    }

    private(set) var document: Document?
    var tokens = [1]
    var images = [NemoChonkImagePlacement]()

    init(_ request: ChatRequest, tokenizer: NemoChonkTokenizer, previous: Document? = nil) throws {
        guard !request.requiresJSON, request.lora == nil, request.noRepeatNgramSize == nil,
              request.toolChoice == .auto else {
            throw ChatRequestIssue("request", "NemoChonk supports automatic tools, without constrained JSON, LoRA or n-gram blocking.")
        }
        let effort = request.reasoningEffort ?? 0.5
        guard (0...1).contains(effort) else { throw ChatRequestIssue("reasoning-effort", "Expected a value from 0 to 1.") }
        let level = effort < 0.25 ? "low" : effort < 0.75 ? "high" : "max"
        var firstUser = true
        for message in request.messages {
            guard message.audioUrl == nil, message.videoUrl == nil else {
                throw ChatRequestIssue("media", "NemoChonk accepts text and images.")
            }
            if message.role == .user && firstUser {
                if let tools = request.tools, !tools.isEmpty {
                    let schemas = try tools.map { try $0.promptSchemaJSONString() }
                    tokens += [5] + tokenizer.encode("[" + schemas.joined(separator: ", ") + "]") + [6]
                }
                tokens += [36] + tokenizer.encode("{\"reasoning_effort\": \"\(level)\"}") + [37]
                firstUser = false
            }
            let end: Int
            switch message.role {
            case .system: tokens.append(17); end = 18
            case .user: tokens.append(3); end = 4
            case .assistant: end = 2
            case .tool: tokens.append(7); end = 8
            }
            var blocks = message.contentBlocks ?? []
            if message.contentBlocks == nil {
                if let image = message.imageUrl { blocks.append(.image(reference: image, identity: image)) }
                if let reasoning = message.reasoningContent { blocks.append(.reasoning(text: reasoning, continuity: nil)) }
                blocks.append(.text(message.content))
                blocks += (message.toolCalls ?? []).map(ChatContentBlock.toolUse)
            }
            for block in blocks {
                switch block {
                case .text(let text):
                    let encoded = previous?.match(text, tokenizer: tokenizer) ?? tokenizer.encode(text)
                    if encoded.count >= 4096 && encoded.count > (document?.tokens.count ?? 0) {
                        document = Document(text: text, tokens: encoded, end: tokens.count + encoded.count)
                    }
                    tokens += encoded
                case .reasoning(let text, _) where message.role == .assistant:
                    tokens += [34] + tokenizer.encode(text) + [35]
                case .image(let reference, _) where message.role == .user || message.role == .tool:
                    try appendImage(reference)
                case .toolUse(let call) where message.role == .assistant:
                    tokens += [9] + tokenizer.encode(call.name) + [32]
                    tokens += tokenizer.encode(ChatJSONValue.object(call.arguments).jsonString)
                default:
                    throw ChatRequestIssue("messages", "Unsupported NemoChonk content block for \(message.role.rawValue).")
                }
            }
            tokens.append(end)
        }
    }

    private mutating func appendImage(_ reference: String) throws {
        let media = try LocalChatImage.decode(reference)
        let image = NemoChonkImage(rgba: media.rgba8, width: media.width, height: media.height)
        images.append((tokens.count, image))
        for row in 0..<image.rows {
            tokens += Array(repeating: 10, count: image.columns)
            tokens.append(row == image.rows - 1 ? 13 : 12)
        }
    }

    func embeddings(_ model: NemoChonkModel) throws -> MLXArray {
        let input = model.embed(MLXArray(tokens.map(Int32.init)))
        if images.isEmpty { return input }
        var parts = [MLXArray]()
        var cursor = 0
        for (start, image) in images {
            let features = try model.imageFeatures(image)
            for row in 0..<image.rows {
                let offset = start + row * (image.columns + 1)
                parts.append(input[cursor..<offset])
                parts.append(features[(row * image.columns)..<((row + 1) * image.columns)])
                cursor = offset + image.columns
            }
        }
        parts.append(input[cursor...])
        return concatenated(parts, axis: 0)
    }

    static func toolCalls(_ ids: [Int], tokenizer: NemoChonkTokenizer, request: ChatRequest) -> [ToolCall] {
        guard let tools = request.tools, !tools.isEmpty else { return [] }
        var calls = [ToolCall]()
        var reasoning = false
        for (i, id) in ids.enumerated() {
            if id == 34 { reasoning = true }
            if id == 35 { reasoning = false }
            guard !reasoning, id == 9 else { continue }
            let body = ids[(i + 1)...].prefix { $0 != 9 }
            guard let args = body.firstIndex(of: 32) else { continue }
            let name = tokenizer.decode(Array(body[..<args]))
            let json = tokenizer.decode(Array(body[(args + 1)...]))
            if let values = try? JSONDecoder().decode([String: ChatJSONValue].self, from: Data(json.utf8)) {
                calls.append(ToolCall(name: name, jsonArguments: values))
            }
        }
        return ToolCallPolicy.validatedCalls(calls, tools: tools, parallelToolCalls: request.parallelToolCalls)
    }
}
