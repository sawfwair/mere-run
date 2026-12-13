import Foundation

public enum LoRA: Codable, Sendable, Hashable {
    case local(path: String, scale: Double)
    case remote(reference: String, scale: Double)
}

public struct Krea2ConditioningRebalance: Codable, Sendable, Hashable {
    public var multiplier: Float
    public var layerWeights: [Float]

    public init(multiplier: Float = 1, layerWeights: [Float] = []) {
        self.multiplier = multiplier
        self.layerWeights = layerWeights
    }
}

public struct GenerationRequest: Codable, Sendable, Hashable {
    public var prompt: String
    public var negativePrompt: String?
    /// Reference images for model families that support edit or personalization modes.
    public var referenceImages: [URL]
    /// Reference strength for FLUX.2 Klein editing (0.0 = preserve, 1.0 = max change).
    public var referenceStrength: Double
    public var width: Int
    public var height: Int
    public var steps: Int
    public var guidanceScale: Double
    public var seed: UInt64?
    public var outputURL: URL
    public var model: String?
    public var maxSequenceLength: Int
    /// Ordered image LoRA adapters. Runtimes that support only one adapter use the first value.
    public var loras: [LoRA]
    public var lora: LoRA? {
        get { loras.first }
        set { loras = newValue.map { [$0] } ?? [] }
    }
    public var enhancePrompt: Bool
    public var inputImage: URL?
    public var strength: Double
    /// Preserve the single reference image aspect ratio for model families that support it.
    public var keepOriginalAspect: Bool
    public var useBetaSigmas: Bool
    public var sigmaShift: Float?
    /// Optional pre-shifted denoising sigmas. The scheduler appends the terminal zero.
    public var sigmas: [Float]?
    public var kreaConditioningRebalance: Krea2ConditioningRebalance?
    public var kreaBaseQuantizationBits: Int?

    public init(
        prompt: String,
        negativePrompt: String? = nil,
        referenceImages: [URL] = [],
        referenceStrength: Double = 0.0,
        width: Int,
        height: Int,
        steps: Int,
        guidanceScale: Double = 0,
        seed: UInt64? = nil,
        outputURL: URL,
        model: String? = nil,
        maxSequenceLength: Int = 512,
        lora: LoRA? = nil,
        loras: [LoRA] = [],
        enhancePrompt: Bool = false,
        inputImage: URL? = nil,
        strength: Double = 0.75,
        keepOriginalAspect: Bool = false,
        useBetaSigmas: Bool = false,
        sigmaShift: Float? = nil,
        sigmas: [Float]? = nil,
        kreaConditioningRebalance: Krea2ConditioningRebalance? = nil,
        kreaBaseQuantizationBits: Int? = nil
    ) {
        self.prompt = prompt
        self.negativePrompt = negativePrompt
        self.referenceImages = referenceImages
        self.referenceStrength = referenceStrength
        self.width = width
        self.height = height
        self.steps = steps
        self.guidanceScale = guidanceScale
        self.seed = seed
        self.outputURL = outputURL
        self.model = model
        self.maxSequenceLength = maxSequenceLength
        self.loras = loras.isEmpty ? lora.map { [$0] } ?? [] : loras
        self.enhancePrompt = enhancePrompt
        self.inputImage = inputImage
        self.strength = strength
        self.keepOriginalAspect = keepOriginalAspect
        self.useBetaSigmas = useBetaSigmas
        self.sigmaShift = sigmaShift
        self.sigmas = sigmas
        self.kreaConditioningRebalance = kreaConditioningRebalance
        self.kreaBaseQuantizationBits = kreaBaseQuantizationBits
    }
}

public enum GenerationStage: String, Sendable, Hashable {
    case loadingModel
    case loadingEncoder
    case encodingText
    case encodingReferenceImages
    case loadingTransformer
    case loadingLoRA
    case denoising
    case loadingVAE
    case decoding
    case saving
}

public struct GenerationProgress: Sendable, Hashable {
    public let stage: GenerationStage
    public let stepIndex: Int
    public let totalSteps: Int

    public init(stage: GenerationStage, stepIndex: Int, totalSteps: Int) {
        self.stage = stage
        self.stepIndex = stepIndex
        self.totalSteps = totalSteps
    }

    public var fractionCompleted: Double {
        guard totalSteps > 0 else { return 0 }
        return Double(stepIndex) / Double(totalSteps)
    }
}

public struct GenerationResult: Sendable, Hashable {
    public let outputURL: URL
    public let seed: UInt64

    public init(outputURL: URL, seed: UInt64) {
        self.outputURL = outputURL
        self.seed = seed
    }
}

public protocol ImageGenerator {
    func generate(
        _ request: GenerationRequest,
        progressHandler: (@Sendable (GenerationProgress) -> Void)?
    ) async throws -> GenerationResult
}

public extension ImageGenerator {
    func generate(_ request: GenerationRequest) async throws -> GenerationResult {
        try await generate(request, progressHandler: nil)
    }
}

// MARK: - Chat Types

public struct ChatMessageToolCall: Sendable, Hashable, Codable {
    public var id: String?
    public var name: String
    public var arguments: [String: OpenAIJSONValue]

    public init(id: String? = nil, name: String, arguments: [String: OpenAIJSONValue]) {
        self.id = id
        self.name = name
        self.arguments = arguments
    }
}

public struct ChatMessage: Sendable, Hashable, Codable {
    public enum Role: String, Sendable, Hashable, Codable {
        case system
        case user
        case assistant
        case tool
    }

    public var role: Role
    public var content: String
    public var imageUrl: String?
    public var audioUrl: String?
    public var videoUrl: String?
    public var reasoningContent: String?
    public var name: String?
    public var toolCallID: String?
    public var toolCalls: [ChatMessageToolCall]?
    /// Ordered, lossless content. Absent in histories written before block support.
    public var contentBlocks: [ChatContentBlock]?
    public var conversationTurn: Int?
    public var toolResultIsError: Bool?
    /// Preparation state, so internal continuation rounds do not clear a result twice.
    public var toolResultCleared: Bool?

    public init(
        role: Role,
        content: String,
        imageUrl: String? = nil,
        audioUrl: String? = nil,
        videoUrl: String? = nil,
        reasoningContent: String? = nil,
        name: String? = nil,
        toolCallID: String? = nil,
        toolCalls: [ChatMessageToolCall]? = nil,
        contentBlocks: [ChatContentBlock]? = nil
    ) {
        self.role = role
        self.content = content
        self.imageUrl = imageUrl
        self.audioUrl = audioUrl
        self.videoUrl = videoUrl
        self.reasoningContent = reasoningContent
        self.name = name
        self.toolCallID = toolCallID
        self.toolCalls = toolCalls
        self.contentBlocks = contentBlocks
        self.conversationTurn = nil
        self.toolResultIsError = nil
        self.toolResultCleared = nil
    }
}

// MARK: - Tool Types

public struct ToolParameterProperty: Sendable, Hashable, Codable {
    public let type: String
    public let description: String

    public init(type: String, description: String) {
        self.type = type
        self.description = description
    }
}

public struct ToolDefinition: Sendable, Hashable, Codable {
    public let name: String
    public let description: String
    public let parameters: [String: ToolParameterProperty]
    public let required: [String]
    /// The complete schema supplied by an API client, including nested constraints.
    public let parameterSchema: [String: OpenAIJSONValue]?

    public init(name: String, description: String, parameters: [String: ToolParameterProperty], required: [String]? = nil) {
        self.name = name
        self.description = description
        self.parameters = parameters
        self.required = required ?? Array(parameters.keys)
        self.parameterSchema = nil
    }

    public init(name: String, description: String, parameterSchema: [String: OpenAIJSONValue]) {
        self.name = name
        self.description = description
        self.parameterSchema = parameterSchema
        self.parameters = (parameterSchema["properties"]?.objectValue ?? [:]).mapValues { schema in
            let property = schema.objectValue ?? [:]
            return ToolParameterProperty(
                type: property["type"]?.stringValue ?? "string",
                description: property["description"]?.stringValue ?? ""
            )
        }
        self.required = parameterSchema["required"]?.arrayValue?.compactMap(\.stringValue) ?? []
    }

    public var parametersJSONSchema: [String: OpenAIJSONValue] {
        parameterSchema ?? [
            "type": .string("object"),
            "properties": .object(parameters.mapValues { property in
                .object(["type": .string(property.type), "description": .string(property.description)])
            }),
            "required": .array(required.map(OpenAIJSONValue.string)),
        ]
    }

    /// Convert to the ToolSpec format expected by swift-transformers applyChatTemplate.
    public func toToolSpec() -> [String: any Sendable] {
        return [
            "type": "function",
            "function": [
                "name": name,
                "description": description,
                "parameters": parametersJSONSchema.mapValues(Self.templateValue),
            ] as [String: any Sendable],
        ] as [String: any Sendable]
    }

    private static func templateValue(_ value: OpenAIJSONValue) -> any Sendable {
        switch value {
        case .string(let value): value
        case .number(let value): value
        case .bool(let value): value
        case .object(let value): value.mapValues(templateValue)
        case .array(let value): value.map(templateValue)
        case .null: Optional<String>.none
        }
    }

    public func promptSchemaJSONString() throws -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let data = try encoder.encode(ToolPromptSchema(definition: self))
        return String(decoding: data, as: UTF8.self)
    }
}

private struct ToolPromptSchema: Encodable {
    let type = "function"
    let function: ToolFunctionSchema

    init(definition: ToolDefinition) {
        self.function = ToolFunctionSchema(definition: definition)
    }
}

private struct ToolFunctionSchema: Encodable {
    let name: String
    let description: String
    let parameters: [String: OpenAIJSONValue]

    init(definition: ToolDefinition) {
        self.name = definition.name
        self.description = definition.description
        self.parameters = definition.parametersJSONSchema
    }
}

public struct ToolCall: Sendable, Hashable {
    public let name: String
    public let arguments: [String: String]
    public let jsonArguments: [String: ChatJSONValue]?

    public init(name: String, arguments: [String: String]) {
        self.name = name
        self.arguments = arguments
        self.jsonArguments = nil
    }

    public init(name: String, jsonArguments: [String: ChatJSONValue]) {
        self.name = name
        self.jsonArguments = jsonArguments
        self.arguments = jsonArguments.mapValues { value in
            if case .string(let string) = value { return string }
            return value.jsonString
        }
    }
}

public enum ChatToolChoice: Sendable, Hashable {
    case auto
    case required
    case function(String)
}

public enum ToolCallPolicy {
    public static func validatedCalls(
        _ calls: [ToolCall],
        tools: [ToolDefinition],
        parallelToolCalls: Bool
    ) -> [ToolCall] {
        let definitions = tools.reduce(into: [String: ToolDefinition]()) { result, tool in
            result[tool.name] = tool
        }
        let validated = calls.filter { call in
            guard let definition = definitions[call.name] else { return false }
            return definition.required.allSatisfy { call.arguments[$0] != nil }
        }
        return parallelToolCalls ? validated : Array(validated.prefix(1))
    }
}

/// Pre-projected float32 audio soft-token embeddings for one user audio clip,
/// shaped `[1, tokenCount, hiddenSize]` when materialized for multimodal prefill.
public struct ChatAudioSoftTokenClip: Sendable, Hashable {
    public let tokenCount: Int
    public let hiddenSize: Int
    public let float32Data: Data

    public init(tokenCount: Int, hiddenSize: Int, float32Data: Data) {
        self.tokenCount = tokenCount
        self.hiddenSize = hiddenSize
        self.float32Data = float32Data
    }

    public init(tokenCount: Int, hiddenSize: Int, float32Values: [Float]) {
        self.tokenCount = tokenCount
        self.hiddenSize = hiddenSize
        self.float32Data = float32Values.withUnsafeBufferPointer { Data(buffer: $0) }
    }
}

public struct ChatRequest: Sendable, Hashable {
    public var prefixCachePolicy: ChatPrefixCachePolicy?
    public var cacheWarmOnly: Bool
    public var reserveOutputContext: Bool
    public var preparedPrompt: ChatPreparedPrompt?
    public var contextEdits: [ChatContextEdit]
    public var messages: [ChatMessage]
    public var maxTokens: Int
    public var temperature: Double
    public var topP: Double
    /// Top-k sampling cutoff; nil leaves the engine's default (no cutoff).
    public var topK: Int?
    /// Min-p sampling cutoff relative to the most likely token; zero disables it.
    public var minP: Double
    /// Additive penalties over tokens generated in this response. Zero disables them.
    public var presencePenalty: Double
    public var frequencyPenalty: Double
    /// Sign-aware penalty over prompt and generated tokens. One disables it.
    public var repetitionPenalty: Double
    /// Optional deterministic seed for runtimes with an explicit random canvas or sampler.
    public var seed: UInt64?
    /// Model-specific reasoning budget. Inkling-Small accepts values from 0 through 0.99.
    public var reasoningEffort: Double?
    public var showThinking: Bool
    public var lora: LoRA?
    public var outputConstraint: ChatOutputConstraint?
    public var requiresJSON: Bool
    public var toolSearch: ChatToolSearch?
    public var tools: [ToolDefinition]?
    public var toolChoice: ChatToolChoice
    public var parallelToolCalls: Bool
    public var stopOnEOS: Bool
    public var stopSequences: [String]
    /// Prevent generation of an n-gram already present in the full prompt and decode history.
    public var noRepeatNgramSize: Int?
    public var kvCacheMode: RuntimeKVCacheMode?
    public var maxContextTokens: Int?
    /// Optional token-distribution diagnostics. Quality runs use the final
    /// target distribution and exact sampling-policy transforms.
    public var logprobCapture: ChatLogprobCapture
    /// Optional semantic region for visible generated tokens. Reasoning and
    /// protocol markup detected by the runtime override this hint.
    public var logprobRegionHint: ChatLogprobRegion?
    /// Emit revision-aware masked-diffusion drafts through `ChatProgress`.
    public var showUnmasking: Bool
    /// Optional pre-projected acoustic soft-token clips aligned with user messages that carry `audioUrl`.
    public var audioSoftTokens: [ChatAudioSoftTokenClip]
    /// Sibling continuations of a raw prompt. Only base checkpoints accept them.
    public var rawCompletion: RawCompletionOptions?

    public init(
        messages: [ChatMessage],
        maxTokens: Int = 512,
        temperature: Double = 0.7,
        topP: Double = 0.9,
        topK: Int? = nil,
        minP: Double = 0,
        presencePenalty: Double = 0,
        frequencyPenalty: Double = 0,
        repetitionPenalty: Double = 1,
        seed: UInt64? = nil,
        reasoningEffort: Double? = nil,
        showThinking: Bool = true,
        lora: LoRA? = nil,
        requiresJSON: Bool = false,
        tools: [ToolDefinition]? = nil,
        toolChoice: ChatToolChoice = .auto,
        parallelToolCalls: Bool = false,
        stopOnEOS: Bool = true,
        stopSequences: [String] = [],
        noRepeatNgramSize: Int? = nil,
        kvCacheMode: RuntimeKVCacheMode? = nil,
        maxContextTokens: Int? = nil,
        logprobCapture: ChatLogprobCapture = .none,
        logprobRegionHint: ChatLogprobRegion? = nil,
        showUnmasking: Bool = false
    ) {
        self.prefixCachePolicy = nil
        self.cacheWarmOnly = false
        self.reserveOutputContext = false
        self.preparedPrompt = nil
        self.contextEdits = []
        self.messages = messages
        self.maxTokens = maxTokens
        self.temperature = temperature
        self.topP = topP
        self.topK = topK
        self.minP = minP
        self.presencePenalty = presencePenalty
        self.frequencyPenalty = frequencyPenalty
        self.repetitionPenalty = repetitionPenalty
        self.seed = seed
        self.reasoningEffort = reasoningEffort
        self.showThinking = showThinking
        self.lora = lora
        self.outputConstraint = nil
        self.requiresJSON = requiresJSON
        self.toolSearch = nil
        self.tools = tools
        self.toolChoice = toolChoice
        self.parallelToolCalls = parallelToolCalls
        self.stopOnEOS = stopOnEOS
        self.stopSequences = stopSequences
        self.noRepeatNgramSize = noRepeatNgramSize
        self.kvCacheMode = kvCacheMode
        self.maxContextTokens = maxContextTokens
        self.logprobCapture = logprobCapture
        self.logprobRegionHint = logprobRegionHint
        self.showUnmasking = showUnmasking
        self.audioSoftTokens = []
        self.rawCompletion = nil
    }
}

public struct ChatDiffusionDiagnostics: Codable, Sendable, Hashable {
    public let seed: UInt64
    public let canvasTokens: Int
    public let denoisingSteps: Int
    public let workTokens: Int
    public let canvasTokensPerSecond: Double
    public let workTokensPerSecond: Double
    public let firstDraftSeconds: Double?

    public init(
        seed: UInt64,
        canvasTokens: Int,
        denoisingSteps: Int,
        workTokens: Int,
        canvasTokensPerSecond: Double,
        workTokensPerSecond: Double,
        firstDraftSeconds: Double? = nil
    ) {
        self.seed = seed
        self.canvasTokens = canvasTokens
        self.denoisingSteps = denoisingSteps
        self.workTokens = workTokens
        self.canvasTokensPerSecond = canvasTokensPerSecond
        self.workTokensPerSecond = workTokensPerSecond
        self.firstDraftSeconds = firstDraftSeconds
    }
}

public struct ChatTiming: Sendable, Hashable {
    public var loadSeconds: Double
    public var prefillSeconds: Double
    public var cacheConversionSeconds: Double?
    public var decodeSeconds: Double
    public var firstTokenSeconds: Double?
    public var kvCacheMode: RuntimeKVCacheMode?
    public var prefillKVCache: String?
    public var decodeKVCache: String?
    public var prefillTokensPerSecond: Double?
    public var decodeTokensPerSecond: Double?

    public init(
        loadSeconds: Double = 0,
        prefillSeconds: Double = 0,
        cacheConversionSeconds: Double? = nil,
        decodeSeconds: Double = 0,
        firstTokenSeconds: Double? = nil,
        kvCacheMode: RuntimeKVCacheMode? = nil,
        prefillKVCache: String? = nil,
        decodeKVCache: String? = nil,
        prefillTokensPerSecond: Double? = nil,
        decodeTokensPerSecond: Double? = nil
    ) {
        self.loadSeconds = loadSeconds
        self.prefillSeconds = prefillSeconds
        self.cacheConversionSeconds = cacheConversionSeconds
        self.decodeSeconds = decodeSeconds
        self.firstTokenSeconds = firstTokenSeconds
        self.kvCacheMode = kvCacheMode
        self.prefillKVCache = prefillKVCache
        self.decodeKVCache = decodeKVCache
        self.prefillTokensPerSecond = prefillTokensPerSecond
        self.decodeTokensPerSecond = decodeTokensPerSecond
    }
}

public struct ChatAccelerationDiagnostics: Codable, Sendable, Hashable {
    public let route: String
    public let draftModel: String?
    public let rounds: Int?
    public let draftedTokens: Int?
    public let acceptedDraftTokens: Int?
    /// Target-only advances after speculative decoding stops paying for itself.
    public let targetOnlyRounds: Int?
    /// Frozen calibration costs, starting with zero proposals (target-only).
    public let roundSecondsByDraftDepth: [Double]?
    /// Frozen rejected-prefix prices for opt-in width-aware selection.
    public let rejectedRoundSecondsByDraftDepth: [Double]?
    /// Counts by proposed depth; index zero is a target-only forward.
    public let draftRoundsByDepth: [Int]?
    /// Parent-indexed tree rounds, separate from linear proposal depths.
    public let treeRounds: Int?
    public let treeRoundsByNodeCount: [Int]?
    /// Rolling online prices for tree widths; unobserved widths are null.
    public let treeRoundSecondsByNodeCount: [Double?]?
    public let acceptanceRate: Double?
    /// Target-confirmed prompt transitions available to the drafter before decode.
    public let draftHistoryTokens: Int?
    /// Present only when synchronized speculative profiling is explicitly enabled.
    public let speculationProfile: ChatSpeculationProfile?

    public init(
        route: String,
        draftModel: String? = nil,
        rounds: Int? = nil,
        draftedTokens: Int? = nil,
        acceptedDraftTokens: Int? = nil,
        targetOnlyRounds: Int? = nil,
        roundSecondsByDraftDepth: [Double]? = nil,
        rejectedRoundSecondsByDraftDepth: [Double]? = nil,
        draftRoundsByDepth: [Int]? = nil,
        treeRounds: Int? = nil,
        treeRoundsByNodeCount: [Int]? = nil,
        treeRoundSecondsByNodeCount: [Double?]? = nil,
        draftHistoryTokens: Int? = nil,
        speculationProfile: ChatSpeculationProfile? = nil
    ) {
        self.route = route
        self.draftModel = draftModel
        self.rounds = rounds
        self.draftedTokens = draftedTokens
        self.acceptedDraftTokens = acceptedDraftTokens
        self.targetOnlyRounds = targetOnlyRounds
        self.roundSecondsByDraftDepth = roundSecondsByDraftDepth
        self.rejectedRoundSecondsByDraftDepth = rejectedRoundSecondsByDraftDepth
        self.draftRoundsByDepth = draftRoundsByDepth
        self.treeRounds = treeRounds
        self.treeRoundsByNodeCount = treeRoundsByNodeCount
        self.treeRoundSecondsByNodeCount = treeRoundSecondsByNodeCount
        self.draftHistoryTokens = draftHistoryTokens
        self.speculationProfile = speculationProfile
        if let draftedTokens, let acceptedDraftTokens, draftedTokens > 0 {
            self.acceptanceRate = Double(acceptedDraftTokens) / Double(draftedTokens)
        } else {
            self.acceptanceRate = nil
        }
    }
}

public struct ChatResponse: Sendable, Hashable {
    public var cacheReadTokens: Int = 0
    public var cacheCreationTokens: Int = 0
    public var generationEvents: [ChatGenerationEvent]?
    public var response: String
    public var tokensGenerated: Int
    public var timing: ChatTiming?
    public var toolCalls: [ToolCall]?
    public var promptTokens: Int?
    public var matchedStopSequence: String? = nil
    public var finishReason: ChatFinishReason?
    public var reasoningContent: String?
    public var hasIncompleteReasoning: Bool
    public var reasoningBlockCount: Int
    public var hasReopenedReasoning: Bool
    public var logprobs: ChatLogprobDiagnostics?
    public var acceleration: ChatAccelerationDiagnostics?
    public var diffusion: ChatDiffusionDiagnostics?
    /// Every continuation of a raw completion request, in index order. `response` holds the first.
    public var rawCompletionChoices: [RawCompletionChoice]?

    public init(
        response: String,
        tokensGenerated: Int,
        timing: ChatTiming? = nil,
        toolCalls: [ToolCall]? = nil,
        promptTokens: Int? = nil,
        finishReason: ChatFinishReason? = nil,
        reasoningContent: String? = nil,
        hasIncompleteReasoning: Bool = false,
        reasoningBlockCount: Int = 0,
        hasReopenedReasoning: Bool = false,
        logprobs: ChatLogprobDiagnostics? = nil,
        acceleration: ChatAccelerationDiagnostics? = nil,
        diffusion: ChatDiffusionDiagnostics? = nil
    ) {
        self.generationEvents = nil
        self.response = response
        self.tokensGenerated = tokensGenerated
        self.timing = timing
        self.toolCalls = toolCalls
        self.promptTokens = promptTokens
        self.finishReason = finishReason
        let trimmedReasoning = reasoningContent?.trimmingCharacters(in: .whitespacesAndNewlines)
        self.reasoningContent = trimmedReasoning?.nilIfEmpty
        self.hasIncompleteReasoning = hasIncompleteReasoning
        self.reasoningBlockCount = reasoningBlockCount
        self.hasReopenedReasoning = hasReopenedReasoning
        self.logprobs = logprobs
        self.acceleration = acceleration
        self.diffusion = diffusion
    }

    public init(
        generatedText: String,
        tokensGenerated: Int,
        showThinking: Bool,
        timing: ChatTiming? = nil,
        toolCalls: [ToolCall]? = nil,
        promptTokens: Int? = nil,
        finishReason: ChatFinishReason? = nil,
        logprobs: ChatLogprobDiagnostics? = nil,
        acceleration: ChatAccelerationDiagnostics? = nil,
        diffusion: ChatDiffusionDiagnostics? = nil
    ) {
        let split = ChatReasoningMarkup.splitThinkBlocks(in: generatedText)
        let visibleResponse = showThinking
            ? generatedText.trimmingCharacters(in: .whitespacesAndNewlines)
            : split.visibleContent
        self.init(
            response: visibleResponse,
            tokensGenerated: tokensGenerated,
            timing: timing,
            toolCalls: toolCalls,
            promptTokens: promptTokens,
            finishReason: finishReason,
            reasoningContent: split.reasoningContent,
            hasIncompleteReasoning: split.hasIncompleteReasoning,
            reasoningBlockCount: split.reasoningBlockCount,
            hasReopenedReasoning: split.hasReopenedReasoning,
            logprobs: logprobs,
            acceleration: acceleration,
            diffusion: diffusion
        )
    }
}

public enum ChatFinishReason: String, Sendable, Hashable {
    case stop
    case stopSequence = "stop_sequence"
    case length
}

public enum TextGenerationStopSequences {
    public static let defaultRenderedChatStops = [
        "<|END_OF_TURN_TOKEN|>",
        "<|END_OFTURN_TOKEN|>",
        "<|CHANNEL_END|>",
        "<|im_end|>",
        "</s>",
        "<|endoftext|>",
    ]

    public static func merged(_ sequences: [String]) -> [String] {
        var seen: Set<String> = []
        var result: [String] = []
        result.reserveCapacity(sequences.count)
        for sequence in sequences {
            guard !sequence.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                  seen.insert(sequence).inserted else {
                continue
            }
            result.append(sequence)
        }
        return result
    }

    public static func firstMatch(
        in text: String,
        sequences: [String]
    ) -> (sequence: String, range: Range<String.Index>)? {
        var first: (sequence: String, range: Range<String.Index>)?
        for sequence in merged(sequences) {
            guard let range = text.range(of: sequence) else {
                continue
            }
            if let current = first {
                if range.lowerBound < current.range.lowerBound
                    || (range.lowerBound == current.range.lowerBound && range.upperBound > current.range.upperBound) {
                    first = (sequence, range)
                }
            } else {
                first = (sequence, range)
            }
        }
        return first
    }

    public static func trimming(
        _ text: String,
        sequences: [String]
    ) -> (text: String, matchedSequence: String?) {
        guard let match = firstMatch(in: text, sequences: sequences) else {
            return (text.trimmingCharacters(in: .whitespacesAndNewlines), nil)
        }
        let trimmed = String(text[..<match.range.lowerBound])
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return (trimmed, match.sequence)
    }
}

public struct ChatReasoningSplit: Sendable, Hashable {
    public var visibleContent: String
    public var reasoningContent: String?
    public var hasIncompleteReasoning: Bool
    public var reasoningBlockCount: Int
    public var hasReopenedReasoning: Bool

    public init(
        visibleContent: String,
        reasoningContent: String? = nil,
        hasIncompleteReasoning: Bool = false,
        reasoningBlockCount: Int = 0,
        hasReopenedReasoning: Bool = false
    ) {
        self.visibleContent = visibleContent
        let trimmedReasoning = reasoningContent?.trimmingCharacters(in: .whitespacesAndNewlines)
        self.reasoningContent = trimmedReasoning?.nilIfEmpty
        self.hasIncompleteReasoning = hasIncompleteReasoning
        self.reasoningBlockCount = reasoningBlockCount
        self.hasReopenedReasoning = hasReopenedReasoning
    }
}

public enum ChatReasoningMarkup {
    private static let openThinkTag = "<think>"
    private static let closeThinkTag = "</think>"

    public static func splitThinkBlocks(in text: String) -> ChatReasoningSplit {
        var visible = ""
        var reasoningParts: [String] = []
        var index = text.startIndex
        var hasIncompleteReasoning = false
        var reasoningBlockCount = 0

        func appendReasoning(_ slice: Substring) {
            let part = String(slice).trimmingCharacters(in: .whitespacesAndNewlines)
            if !part.isEmpty {
                reasoningParts.append(part)
            }
        }

        while index < text.endIndex {
            let remaining = index..<text.endIndex
            let openRange = text.range(of: openThinkTag, options: .caseInsensitive, range: remaining)
            let closeRange = text.range(of: closeThinkTag, options: .caseInsensitive, range: remaining)

            if let closeRange {
                let closeBeforeOpen = openRange.map { closeRange.lowerBound < $0.lowerBound } ?? true
                if closeBeforeOpen {
                    let prefix = text[index..<closeRange.lowerBound]
                    let prefixIsOnlyReasoning = visible
                        .trimmingCharacters(in: .whitespacesAndNewlines)
                        .isEmpty && reasoningParts.isEmpty
                    if prefixIsOnlyReasoning {
                        reasoningBlockCount += 1
                        appendReasoning(prefix)
                    } else {
                        visible += prefix
                    }
                    index = closeRange.upperBound
                    continue
                }
            }

            guard let openRange else {
                visible += text[index...]
                break
            }

            visible += text[index..<openRange.lowerBound]
            reasoningBlockCount += 1
            let reasoningStart = openRange.upperBound
            if let closeRange = text.range(
                of: closeThinkTag,
                options: .caseInsensitive,
                range: reasoningStart..<text.endIndex
            ) {
                appendReasoning(text[reasoningStart..<closeRange.lowerBound])
                index = closeRange.upperBound
            } else {
                appendReasoning(text[reasoningStart..<text.endIndex])
                hasIncompleteReasoning = true
                break
            }
        }

        return ChatReasoningSplit(
            visibleContent: visible.trimmingCharacters(in: .whitespacesAndNewlines),
            reasoningContent: reasoningParts.joined(separator: "\n\n"),
            hasIncompleteReasoning: hasIncompleteReasoning,
            reasoningBlockCount: reasoningBlockCount,
            hasReopenedReasoning: reasoningBlockCount > 1
        )
    }
}

public enum ChatStage: String, Sendable, Hashable {
    case loadingModel
    case encoding
    case generating
}

public struct ChatDiffusionProgress: Sendable, Hashable {
    public let draftText: String
    public let step: Int
    public let totalSteps: Int
    public let canvasIndex: Int
    public let blockComplete: Bool

    public init(
        draftText: String,
        step: Int,
        totalSteps: Int,
        canvasIndex: Int,
        blockComplete: Bool = false
    ) {
        self.draftText = draftText
        self.step = step
        self.totalSteps = totalSteps
        self.canvasIndex = canvasIndex
        self.blockComplete = blockComplete
    }
}

public struct ChatProgress: Sendable, Hashable {
    public let stage: ChatStage
    public let message: String?
    public let diffusion: ChatDiffusionProgress?
    public let event: ChatGenerationEvent?
    /// Cumulative native decoding, before channel and tool markup is removed.
    public let decodedText: String?
    /// One decoded token of a raw completion that asked for streamed tokens.
    public let rawCompletionToken: RawCompletionToken?

    public init(
        stage: ChatStage,
        message: String? = nil,
        diffusion: ChatDiffusionProgress? = nil,
        event: ChatGenerationEvent? = nil,
        decodedText: String? = nil,
        rawCompletionToken: RawCompletionToken? = nil
    ) {
        self.stage = stage
        self.message = message
        self.diffusion = diffusion
        self.event = event
        self.decodedText = decodedText
        self.rawCompletionToken = rawCompletionToken
    }
}

public protocol ChatGenerator {
    func chat(
        _ request: ChatRequest,
        progressHandler: (@Sendable (ChatProgress) -> Void)?
    ) async throws -> ChatResponse
}

private extension String {
    var nilIfEmpty: String? {
        isEmpty ? nil : self
    }
}
