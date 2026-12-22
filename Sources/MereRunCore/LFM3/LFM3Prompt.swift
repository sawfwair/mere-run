import Foundation
import MediaIO
import MereRunLFM3Model
import MLX

/// Render the released chat format without executing code from the snapshot.
/// Keep image references separate so text cannot supply extra feature slots.
struct LFM3Prompt {
    let text: String
    let references: [String]

    init(_ request: ChatRequest) throws {
        var messages = request.messages[...]
        var system = ""
        if messages.first?.role == .system { system = messages.removeFirst().content }
        if let tools = request.tools, !tools.isEmpty {
            let lines = try tools.map(Self.render)
            if !system.isEmpty { system += "\n\n" }
            system += "<tools>\n" + lines.joined(separator: "\n") + "\n</tools>"
        }
        var prompt = "<|startoftext|>"
        if !system.isEmpty { prompt += "<|im_start|>system\n\(system)<|im_end|>\n" }
        var images: [String] = []
        var results: [ChatContentBlock] = []
        let lastUser = messages.lastIndex { $0.role == .user } ?? -1
        for index in messages.indices {
            let message = messages[index]
            if message.role == .tool {
                let next = index + 1 < messages.endIndex ? messages[index + 1] : nil
                let merge = next?.role == .tool && message.toolCallID?.isEmpty == false
                    && message.toolCallID == next?.toolCallID
                if let body = try Self.toolResponse(message, merging: merge, results: &results,
                                                    tools: request.tools ?? [], images: &images) {
                    prompt += "<|im_start|>tool\n\(body)<|im_end|>\n"
                }
                continue
            }
            var body = ""
            var calls = message.toolCalls ?? []
            var reasoning = message.reasoningContent
            func image(_ reference: String) throws {
                guard message.role == .user else {
                    throw ChatRequestIssue("image", "expected an image in a user or tool message")
                }
                images.append(reference)
                body += Self.imageSlot
            }
            if let blocks = message.contentBlocks {
                for block in blocks {
                    switch block {
                    case .text(let value): body += value
                    case .image(let reference, _): try image(reference)
                    case .reasoning(let value, _): reasoning = value
                    case .toolUse(let call):
                        if message.toolCalls == nil { calls.append(call) }
                    case .document, .toolReference, .toolResult:
                        throw ChatRequestIssue("messages", "LFM3 expects text, images or native tool messages")
                    }
                }
            } else {
                if let reference = message.imageUrl { try image(reference) }
                body += message.content
            }
            if message.role == .assistant {
                if index < lastUser {
                    if let end = body.range(of: "</think>", options: .backwards) {
                        body = String(body[end.upperBound...]).trimmingCharacters(in: .whitespacesAndNewlines)
                    }
                    body = "<think></think>" + body
                } else if let reasoning, !body.contains("</think>") {
                    body = "<think>\(reasoning)</think>" + body
                } else if !body.contains("</think>") {
                    body = "<think></think>" + body
                }
                body += try calls.map(Self.render).joined(separator: "\n\n")
            }
            prompt += "<|im_start|>\(message.role.rawValue)\n\(body)<|im_end|>\n"
        }
        prompt += "<|im_start|>assistant\n" + (request.showThinking ? "<think>" : "<think></think>")
        text = prompt
        references = images
    }

    private static let imageSlot = "<|vision_start|><|image|><|vision_end|>"

    private static func render(_ tool: ToolDefinition) throws -> String {
        let name = try LFM2PromptJSON.render(.string(tool.name))
        let description = try LFM2PromptJSON.render(.string(tool.description))
        let parameters = try LFM2PromptJSON.render(.object(tool.parametersJSONSchema))
        return "{\"name\": \(name), \"description\": \(description), \"parameters\": \(parameters)}"
    }

    /// Liquid joins adjacent results for the same tool call and groups
    /// consecutive references to tools that are available on this request.
    private static func toolResponse(
        _ message: ChatMessage, merging: Bool, results: inout [ChatContentBlock],
        tools: [ToolDefinition], images: inout [String]
    ) throws -> String? {
        if let blocks = message.contentBlocks {
            results += blocks
        } else {
            if let reference = message.imageUrl {
                results.append(.image(reference: reference, identity: reference))
            }
            if !merging && results.isEmpty && message.content.contains("<tool_response>") {
                return message.content
            }
            if !message.content.isEmpty { results.append(.text(message.content)) }
        }
        if merging { return nil }
        var lines = ["<tool_response>"]
        var additional = false
        for block in results {
            if case .toolReference(let name) = block {
                guard let tool = tools.first(where: { $0.name == name }) else {
                    throw ChatRequestIssue("tools", "LFM3 tool reference \(name) is missing from this request")
                }
                if !additional { lines.append("<additional_tools>") }
                additional = true
                lines.append(try render(tool))
                continue
            }
            if additional {
                lines.append("</additional_tools>")
                additional = false
            }
            switch block {
            case .text(let value): lines.append(value)
            case .image(let reference, _):
                images.append(reference)
                lines.append(imageSlot)
            default:
                throw ChatRequestIssue("messages", "LFM3 tool results expect text, images or tool references")
            }
        }
        if additional { lines.append("</additional_tools>") }
        if results.isEmpty { lines.append("") }
        results.removeAll(keepingCapacity: true)
        lines.append("</tool_response>")
        return lines.joined(separator: "\n")
    }

    private static func render(_ call: ChatMessageToolCall) throws -> String {
        var result = "<tool_call>\n<function=\(call.name)>\n"
        for key in call.arguments.keys.sorted() {
            guard let argument = call.arguments[key] else { continue }
            let value: String
            if case .string(let string) = argument { value = string }
            else { value = try LFM2PromptJSON.render(argument) }
            result += "<parameter=\(key)>\n\(value)\n</parameter>\n"
        }
        return result + "</function>\n</tool_call>"
    }

    func prepare(
        tokenizer: LFM2TokenizerAndTemplate, variant: LFM3Variant, context: Int,
        encoder: LFM3Model?
    ) throws -> (tokens: [Int], features: [MLXArray]) {
        guard references.isEmpty || variant == .vision else { throw ChatRequestIssue("image", "requires LFM3-VL-2B") }
        let ids = tokenizer.encodeRaw(text)
        guard ids.count <= context else { throw ChatRequestIssue("messages", "prompt exceeds the context budget") }
        guard ids.count(where: { $0 == LFM3Variant.image }) == references.count else {
            throw ChatRequestIssue("image", "image placeholder count differs from the image count")
        }
        if references.isEmpty { return (ids, []) }
        var tokens: [Int] = [], features: [MLXArray] = []
        var index = 0
        for id in ids {
            guard id == LFM3Variant.image else { tokens.append(id); continue }
            try Task.checkCancellation()
            let original = try Self.decodeImage(references[index])
            let grid = try LFM3ImageGrid(width: original.width, height: original.height)
            guard grid.tokens <= context - tokens.count else { throw ChatRequestIssue("image", "exceeds the context budget") }
            tokens += repeatElement(id, count: grid.tokens)
            if let encoder {
                let image = try MediaImageIO.bicubicResizedRGB(original, width: grid.width, height: grid.height)
                features.append(try encoder.encodeImage(grid: grid, rgba: image.rgba8))
            }
            index += 1
        }
        guard tokens.count <= context else { throw ChatRequestIssue("messages", "prompt and images exceed the context budget") }
        return (tokens, features)
    }

    private static func decodeImage(_ reference: String) throws -> MediaImage {
        if reference.hasPrefix("data:") {
            guard let comma = reference.firstIndex(of: ","), reference[..<comma].hasSuffix(";base64"),
                  let data = Data(base64Encoded: String(reference[reference.index(after: comma)...])) else {
                throw ChatRequestIssue("image", "invalid base64 image data URL")
            }
            return try MediaImageIO.decode(data: data)
        }
        if let url = URL(string: reference), url.scheme != nil {
            guard url.isFileURL, url.host?.isEmpty != false || url.host == "localhost" else {
                throw ChatRequestIssue("image", "use a local file or base64 image data URL")
            }
            return try MediaImageIO.decode(url)
        }
        return try MediaImageIO.decode(URL(fileURLWithPath: (reference as NSString).expandingTildeInPath))
    }
}
