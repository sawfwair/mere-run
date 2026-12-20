import Foundation
@preconcurrency import Hub
@preconcurrency import Tokenizers

public final class MuseGlimmerTokenizerAndTemplate: @unchecked Sendable {
    let constrainedBytes: MuseGlimmerTokenBytes?
    public let tokenizer: any Tokenizer
    public let maxLength: Int
    public let eosTokenIds: [Int]
    public let imageTokenId: Int
    public let imageStartTokenId: Int
    public let imageEndTokenId: Int

    private init(
        tokenizer: any Tokenizer,
        constrainedBytes: MuseGlimmerTokenBytes?,
        maxLength: Int,
        eosTokenIds: [Int],
        imageTokenId: Int,
        imageStartTokenId: Int,
        imageEndTokenId: Int
    ) {
        self.tokenizer = tokenizer
        self.constrainedBytes = constrainedBytes
        self.maxLength = maxLength
        self.eosTokenIds = eosTokenIds
        self.imageTokenId = imageTokenId
        self.imageStartTokenId = imageStartTokenId
        self.imageEndTokenId = imageEndTokenId
    }

    static func load(
        from rootURL: URL,
        generationConfig: MuseGlimmerGenerationConfig,
        maxLengthOverride: Int? = nil,
        hubApi: HubApi = .shared
    ) async throws -> MuseGlimmerTokenizerAndTemplate {
        let tokenizer = try await AutoTokenizer.from(modelFolder: rootURL, hubApi: hubApi)
        guard let imageTokenId = tokenizer.convertTokenToId("<|patch|>"),
              let imageStartTokenId = tokenizer.convertTokenToId("<|image_start|>"),
              let imageEndTokenId = tokenizer.convertTokenToId("<|image_end|>") else {
            throw MuseGlimmerError.unsupportedConfiguration(
                "Muse Glimmer tokenizer is missing one or more required image tokens."
            )
        }
        let configuredMaxLength = generationConfig.maxLength ?? MuseGlimmerResources.defaultContextLength
        let stopIds = Array(Set(generationConfig.eosTokenIds + [tokenizer.eosTokenId].compactMap { $0 })).sorted()
        return MuseGlimmerTokenizerAndTemplate(
            tokenizer: tokenizer,
            constrainedBytes: try MuseGlimmerTokenBytes(data: Data(contentsOf: rootURL.appendingPathComponent("tokenizer.json"))),
            maxLength: maxLengthOverride ?? configuredMaxLength,
            eosTokenIds: stopIds,
            imageTokenId: imageTokenId,
            imageStartTokenId: imageStartTokenId,
            imageEndTokenId: imageEndTokenId
        )
    }

    public func encodeForGeneration(
        messages: [ChatMessage],
        tools: [ToolDefinition]? = nil,
        reasoningStrength: String,
        currentDate: String,
        maxLength: Int,
        truncate: Bool = true,
        addGenerationPrompt: Bool = true
    ) throws -> [Int] {
        let toolSpecs: [ToolSpec]? = tools?.isEmpty == false ? tools?.map { $0.toToolSpec() } : nil
        var encoded = try tokenizer.applyChatTemplate(
            messages: Self.renderMessages(messages),
            chatTemplate: nil,
            addGenerationPrompt: addGenerationPrompt,
            truncation: false,
            maxLength: nil,
            tools: toolSpecs,
            additionalContext: [
                "reasoning_strength": reasoningStrength,
                "reasoning_effort": reasoningStrength,
                "current_date": currentDate,
            ]
        )
        let targetLength = min(maxLength, self.maxLength)
        if truncate, encoded.count > targetLength {
            encoded = Array(encoded.suffix(targetLength))
        }
        return encoded
    }

    public func decode(tokens: [Int]) -> String {
        tokenizer.decode(tokens: tokens)
    }

    func bytes(token: Int) -> [UInt8] { constrainedBytes?.bytes(id: token, spelling: tokenizer.convertIdToToken(token)) ?? [] }

    public func decode(token: Int) -> String {
        tokenizer.decode(tokens: [token])
    }

    static func renderMessages(_ messages: [ChatMessage]) -> [Message] {
        messages.map { message in
            var rendered: Message = ["role": message.role.rawValue]
            if let blocks = message.contentBlocks {
                rendered["content"] = blocks.flatMap { block -> [[String: any Sendable]] in
                    switch block {
                    case .text(let text): return [["type": "text", "text": text]]
                    case .image(let reference, _): return [["type": "image", "image_url": reference]]
                    case .document(let document):
                        var content: [[String: any Sendable]] = []
                        let metadata = [document.title, document.context].compactMap { $0 }.joined(separator: "\n")
                        if !metadata.isEmpty { content.append(["type": "text", "text": metadata]) }
                        for (index, text) in document.pages.enumerated() {
                            content.append(["type": "text", "text": "<page number=\"\(index + 1)\">\n\(text)"])
                            if let images = document.pageImages, images.indices.contains(index) {
                                content.append(["type": "image", "image_url": images[index]])
                            }
                            content.append(["type": "text", "text": "</page>"])
                        }
                        return content
                    case .toolReference(let name): return [["type": "text", "text": "Discovered tool: " + name]]
                    default: return []
                    }
                }
            } else if let image = message.imageUrl, !image.isEmpty {
                rendered["content"] = [
                    ["type": "image", "image_url": image],
                    ["type": "text", "text": message.content],
                ] as [[String: String]]
            } else {
                rendered["content"] = message.content
            }

            if let reasoning = message.reasoningContent, !reasoning.isEmpty {
                rendered["reasoning_content"] = reasoning
            }
            if let name = message.name, !name.isEmpty {
                rendered["name"] = name
            }
            if let toolCallID = message.toolCallID, !toolCallID.isEmpty {
                rendered["tool_call_id"] = toolCallID
            }
            if let calls = message.toolCalls, !calls.isEmpty {
                rendered["tool_calls"] = calls.map { call -> [String: any Sendable] in
                    var result: [String: any Sendable] = [
                        "function": [
                            "name": call.name,
                            "arguments": call.arguments.mapValues(renderJSONValue),
                        ] as [String: any Sendable],
                    ]
                    if let id = call.id, !id.isEmpty {
                        result["id"] = id
                    }
                    return result
                }
            }
            return rendered
        }
    }

    private static func renderJSONValue(_ value: OpenAIJSONValue) -> any Sendable {
        switch value {
        case .string(let value): value
        case .number(let value): value
        case .bool(let value): value
        case .object(let value): value.mapValues(renderJSONValue)
        case .array(let value): value.map(renderJSONValue)
        case .null: Optional<String>.none
        }
    }
}
