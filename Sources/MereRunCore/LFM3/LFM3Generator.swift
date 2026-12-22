import Foundation
import MereRunDecode
import MereRunEnvironment
import MereRunLFM3Model
import MereRunTensor
import MLX

public typealias LFM3DFlash2Stats = LFM3DecodeStats

/// A resident pair of compatible checkpoints. Sampling, model histories,
/// images and speculative proposals are scoped to a single chat request.
public actor LFM3Generator: ChatGenerator {
    private struct Loaded {
        let root: URL
        let model: LFM3Model
        let tokenizer: LFM2TokenizerAndTemplate
        let nodes: Int
    }

    private let modelId: String
    private var loaded: Loaded?
    private var stats: LFM3DecodeStats?
    private var epoch = 0

    public init(modelId: String = LFM3Resources.text.id) { self.modelId = modelId }

    public func dflash2Stats() -> LFM3DFlash2Stats? { stats }

    public func unload() {
        epoch += 1
        loaded = nil
        stats = nil
        Memory.clearCache()
    }

    public func prepare(modelPath: String?, progressHandler: (@Sendable (ChatProgress) -> Void)? = nil) async throws {
        try await MLXRequestStreams.withStream(isolation: self) {
            _ = try await load(modelPath, progress: progressHandler)
        }
    }

    static func draftNodes(environment: [String: String] = ProcessInfo.processInfo.environment) throws -> Int {
        guard MereRunEnvironmentSwitch.isEnabled("MERERUN_LFM3_DFLASH2", default: true, environment: environment) else {
            return 0
        }
        guard let raw = environment["MERERUN_LFM3_DFLASH2_TREE_NODES"] else { return 15 }
        guard let count = Int(raw), (1...15).contains(count) else {
            throw ChatRequestIssue("MERERUN_LFM3_DFLASH2_TREE_NODES", "must be an integer from 1 to 15")
        }
        return count
    }

    private func load(_ path: String?, progress: (@Sendable (ChatProgress) -> Void)?) async throws -> Loaded {
        try Task.checkCancellation()
        let expected = LFM3Resources.matching(modelId)
        let id = expected?.id ?? modelId
        guard let path = path ?? LFM3Resources.localModelRoot(for: modelId)
                ?? ManagedModelResolver.resolveInstalledModel(id: id)?.path else {
            throw ChatRequestIssue("model", expected?.installationHint ?? "Pass a local LFM3 bundle or a managed LFM3 model ID.")
        }
        let root = URL(fileURLWithPath: path).standardizedFileURL
        if let loaded, loaded.root == root { return loaded }
        let nodes = try Self.draftNodes()
        let variant = try LFM3Variant.read(from: root.appending(path: "config.json"))
        guard expected == nil || expected?.variant == variant else {
            throw ChatRequestIssue("model", "the \(variant.rawValue) checkpoint does not match \(id)")
        }
        progress?(.init(stage: .loadingModel, message: "Loading \(variant.rawValue)"))
        let startEpoch = epoch
        let tokenizer = try await LFM2TokenizerAndTemplate.load(from: root, maxLengthOverride: variant.contextLength)
        try Task.checkCancellation()
        guard epoch == startEpoch else { throw CancellationError() }
        if let loaded, loaded.root == root { return loaded }
        guard tokenizer.encodeRaw("<|startoftext|><|im_start|><|im_end|><think></think>") ==
                [124894, 124899, LFM3Variant.eos, 124901, 124902],
              variant == .text || tokenizer.encodeRaw("<|vision_start|><|image|><|vision_end|>") ==
                [125009, LFM3Variant.image, 125010] else {
            throw ChatRequestIssue("tokenizer", "special token IDs do not match \(variant.rawValue)")
        }
        loaded = nil
        let metal = MereRunEnvironmentSwitch.isEnabled("MERERUN_LFM3_METAL", default: true)
        let table = ProcessInfo.processInfo.environment["MERERUN_LFM3_FREQUENCY_TABLE"].flatMap {
            $0.isEmpty ? nil : URL(fileURLWithPath: $0)
        }
        let model = try LFM3Model(root: root, variant: variant, enableDraft: nodes > 0, useMetal: metal,
                                  frequencyTable: table)
        let result = Loaded(root: root, model: model, tokenizer: tokenizer, nodes: nodes)
        loaded = result
        return result
    }

    private static func prompt(_ request: ChatRequest, loaded: Loaded, countOnly: Bool) throws
        -> (prepared: ChatPreparedPrompt, features: [MLXArray]) {
        try ChatRequestResolver.validate(request)
        guard request.lora == nil, !request.requiresJSON, request.outputConstraint == nil,
              request.noRepeatNgramSize == nil, request.kvCacheMode == nil || request.kvCacheMode == .default,
              request.messages.allSatisfy({ $0.audioUrl == nil && $0.videoUrl == nil }) else {
            throw ChatRequestIssue("request", "LFM3 supports text and tool messages, plus still images on LFM3-VL")
        }
        let variant = loaded.model.variant
        let context = min(request.maxContextTokens ?? variant.contextLength, variant.contextLength)
        let prompt = try LFM3Prompt(request).prepare(tokenizer: loaded.tokenizer, variant: variant,
            context: context, encoder: countOnly ? nil : loaded.model)
        return try (ChatPreparedPrompt(tokens: prompt.tokens, contextLimit: context), prompt.features)
    }

    public func preparePrompt(_ request: ChatRequest, modelPath: String?) async throws -> ChatPreparedPrompt {
        try await MLXRequestStreams.withStream(isolation: self) {
            let loaded = try await load(modelPath, progress: nil)
            return try Self.prompt(request, loaded: loaded, countOnly: true).prepared
        }
    }

    public func chat(_ request: ChatRequest, progressHandler: (@Sendable (ChatProgress) -> Void)?) async throws -> ChatResponse {
        try await chat(request, modelPath: loaded?.root.path, progressHandler: progressHandler)
    }

    public func chat(
        _ request: ChatRequest, modelPath: String?, progressHandler: (@Sendable (ChatProgress) -> Void)? = nil
    ) async throws -> ChatResponse {
        try await MLXRequestStreams.withStream(isolation: self) {
            stats = nil
            let start = ProcessInfo.processInfo.systemUptime
            let loaded = try await load(modelPath, progress: progressHandler)
            let loadEnd = ProcessInfo.processInfo.systemUptime
            progressHandler?(.init(stage: .encoding, message: "Encoding prompt"))
            let (prompt, features) = try Self.prompt(request, loaded: loaded, countOnly: false)
            let remaining = prompt.contextLimit - prompt.tokens.count
            guard remaining > 0, !request.reserveOutputContext || request.maxTokens <= remaining else {
                throw ChatRequestIssue("max_tokens", "prompt and requested output exceed the model context")
            }
            let config = GenerationConfig(
                maxTokens: min(remaining, request.maxTokens), temperature: Float(request.temperature),
                topK: request.topK ?? 0, topP: Float(request.topP), minP: Float(request.minP),
                repetitionPenalty: Float(request.repetitionPenalty), repetitionContextSize: 64,
                presencePenalty: Float(request.presencePenalty), frequencyPenalty: Float(request.frequencyPenalty),
                penaltyPromptTokenCount: prompt.tokens.count, topPPrefilter: 0
            )
            var stream = LFM3GenerationStream(showThinking: request.showThinking, stops: request.stopSequences,
                                              parseTools: request.tools?.isEmpty == false, handler: progressHandler)
            let encodeEnd = ProcessInfo.processInfo.systemUptime
            let result = try loaded.model.generate(
                prompt: prompt.tokens, imageFeatures: features, config: config, seed: request.seed,
                nodes: loaded.nodes, stopOnEOS: request.stopOnEOS
            ) { token in
                try Task.checkCancellation()
                return stream.append(token, decode: loaded.tokenizer.decode(tokens:))
            }
            stream.finish(decode: loaded.tokenizer.decode(tokens:))
            stats = result.stats
            let prefill = encodeEnd - loadEnd + result.stats.prefillSeconds
            let timing = ChatTiming(
                loadSeconds: loadEnd - start, prefillSeconds: prefill, decodeSeconds: result.stats.decodeSeconds,
                firstTokenSeconds: result.stats.firstTokenSeconds, kvCacheMode: .default,
                prefillKVCache: "fp16", decodeKVCache: "fp16",
                prefillTokensPerSecond: prefill > 0 ? Double(prompt.tokens.count) / prefill : nil,
                decodeTokensPerSecond: result.tokens.count > 1 && result.stats.decodeSeconds > 0
                    ? Double(result.tokens.count - 1) / result.stats.decodeSeconds : 0
            )
            let toolCalls = try Self.toolCalls(stream.text, request: request, ended: result.ended)
            let draft = result.stats.nodes > 0
            var response = ChatResponse(
                generatedText: toolCalls == nil ? stream.text : Q35ToolParser.visibleText(stream.text),
                tokensGenerated: result.tokens.count,
                showThinking: request.showThinking, timing: timing, toolCalls: toolCalls,
                promptTokens: prompt.tokens.count,
                finishReason: stream.matchedStop != nil ? .stopSequence : (result.ended ? .stop : .length),
                acceleration: .init(
                    route: draft ? "lfm3-dflash2" : "lfm3", draftModel: draft ? loaded.model.variant.draftFile : nil,
                    rounds: result.stats.rounds, draftedTokens: result.stats.drafted,
                    acceptedDraftTokens: result.stats.accepted,
                    targetOnlyRounds: result.stats.rounds - result.stats.treeRounds, treeRounds: result.stats.treeRounds
                )
            )
            response.generationEvents = stream.events
            if !request.showThinking { response.reasoningContent = nil }
            response.matchedStopSequence = stream.matchedStop
            return response
        }
    }

    private static func toolCalls(_ text: String, request: ChatRequest, ended: Bool) throws -> [ToolCall]? {
        guard let tools = request.tools, !tools.isEmpty else { return nil }
        let visible = ChatReasoningMarkup.splitThinkBlocks(in: text).visibleContent
        guard ended || visible.hasSuffix(Q35ToolParser.closingTag) else { return nil }
        // Both families use the same <function=...><parameter=...> protocol.
        let parsed = try Q35ToolParser.validatedToolCalls(visible, tools: tools, parallel: request.parallelToolCalls)
        return parsed.isEmpty ? nil : parsed
    }
}
