import Foundation
import MLX
import MLXRandom
import MereRunNemoChonkModel

public actor NemoChonkGenerator: ChatGenerator {
    private var loaded: (root: URL, tokenizer: NemoChonkTokenizer, model: NemoChonkModel)?

    public init() {}

    private func load(_ path: String?, _ progress: (@Sendable (ChatProgress) -> Void)?) throws {
        guard let path else {
            throw ChatRequestIssue("model", "Run 'mere.run model pull \(NemoChonkResources.modelID)' or pass the original checkpoint directory.")
        }
        let root = URL(fileURLWithPath: path).standardizedFileURL
        if loaded?.root == root { return }
        try Task.checkCancellation()
        unload()
        progress?(ChatProgress(stage: .loadingModel, message: "Loading NemoChonk Nano Preview"))
        loaded = (root, try NemoChonkTokenizer(root: root), try NemoChonkModel(root: root))
    }

    public func prepare(modelPath: String?, progressHandler: (@Sendable (ChatProgress) -> Void)?) async throws {
        try await MLXRequestStreams.withStream(isolation: self) {
            try load(modelPath, progressHandler)
        }
    }

    public func unload() {
        loaded = nil
        Memory.clearCache()
    }

    private func context(_ request: ChatRequest) -> Int {
        min(request.maxContextTokens ?? 8192, NemoChonkResources.maximumContextLength)
    }

    func runtimePreparePrompt(_ request: ChatRequest, modelPath: String?) async throws -> ChatPreparedPrompt {
        guard let modelPath else { throw ChatRequestIssue("model", "NemoChonk requires a checkpoint directory.") }
        let root = URL(fileURLWithPath: modelPath).standardizedFileURL
        let tokenizer: NemoChonkTokenizer
        if let loaded, loaded.root == root { tokenizer = loaded.tokenizer }
        else { tokenizer = try NemoChonkTokenizer(root: root) }
        let prompt = try NemoChonkPrompt(request, tokenizer: tokenizer)
        return try ChatPreparedPrompt(tokens: prompt.tokens, contextLimit: context(request))
    }

    public func chat(_ request: ChatRequest, progressHandler: (@Sendable (ChatProgress) -> Void)?) async throws -> ChatResponse {
        try await chat(request, modelPath: loaded?.root.path, progressHandler: progressHandler)
    }

    public func chat(_ request: ChatRequest, modelPath: String?,
                     progressHandler: (@Sendable (ChatProgress) -> Void)?) async throws -> ChatResponse {
        try await MLXRequestStreams.withStream(isolation: self) {
            let start = Date()
            try load(modelPath, progressHandler)
            guard let (_, tokenizer, model) = loaded else { throw ChatRequestIssue("model", "NemoChonk is not loaded.") }
            let loadTime = Date().timeIntervalSince(start)
            if let seed = request.seed { MLXRandom.seed(seed) }
            let prefill = Date()
            let prompt = try NemoChonkPrompt(request, tokenizer: tokenizer)
            let n = prompt.tokens.count
            let budget = min(request.maxTokens, context(request) - n)
            guard budget > 0 else { throw ChatRequestIssue("context-size", "Leave room for output after \(n) prompt tokens.") }
            let embeddings = try prompt.embeddings(model)
            let cache = NemoChonkCache()
            var logits: MLXArray?
            for i in stride(from: 0, to: n, by: 32) {
                let end = min(n, i + 32)
                let output = try model.forward(embeddings[i..<end], cache: cache, logits: end == n)
                if end == n { logits = output }
            }
            guard let logits else { throw ChatRequestIssue("messages", "Empty prompt.") }
            eval(logits)
            let prefillTime = Date().timeIntervalSince(prefill)
            let sampling = GenerationConfig(
                maxTokens: budget, temperature: Float(request.temperature), topK: request.topK ?? 0,
                topP: Float(request.topP), minP: Float(request.minP),
                repetitionPenalty: Float(request.repetitionPenalty), repetitionContextSize: Int.max,
                presencePenalty: Float(request.presencePenalty), frequencyPenalty: Float(request.frequencyPenalty),
                penaltyPromptTokenCount: n)
            var output = ""
            let result = try AutoregressiveDecodeEngine.decode(
                .init(initialLogits: logits, generationConfig: sampling, eosTokens: request.stopOnEOS ? [2] : [],
                      tokenBudget: budget, historySeedTokens: prompt.tokens, logprobCapture: request.logprobCapture,
                      logprobRegion: request.logprobRegionHint ?? .visible),
                stepForward: { try model.forward(model.embed($0), cache: cache) },
                decodeToken: { tokenizer.decode([$0]) },
                decodeTokens: { ids in
                    output = tokenizer.response(ids)
                    let text = TextGenerationStopSequences.trimming(output, sequences: request.stopSequences).text
                    return request.showThinking ? text : ChatReasoningMarkup.splitThinkBlocks(in: text).visibleContent
                },
                emitPiece: { _, text in progressHandler?(ChatProgress(stage: .generating, message: text)) },
                shouldContinue: { _, _ in
                    TextGenerationStopSequences.trimming(output, sequences: request.stopSequences).matchedSequence == nil
                },
                checkCancellation: { try Task.checkCancellation() })
            let trimmed = TextGenerationStopSequences.trimming(output, sequences: request.stopSequences)
            let calls = NemoChonkPrompt.toolCalls(result.generatedTokens, tokenizer: tokenizer, request: request)
            return ChatResponse(
                generatedText: trimmed.text, tokensGenerated: result.generatedTokens.count, showThinking: request.showThinking,
                timing: ChatTiming(loadSeconds: loadTime, prefillSeconds: prefillTime, decodeSeconds: result.decodeSeconds,
                                   firstTokenSeconds: result.firstTokenSeconds, kvCacheMode: .default,
                                   prefillKVCache: "bf16", decodeKVCache: "bf16"),
                toolCalls: calls.isEmpty ? nil : calls, promptTokens: n,
                finishReason: trimmed.matchedSequence != nil ? .stopSequence : (result.generatedTokens.count == budget ? .length : .stop),
                logprobs: result.logprobs)
        }
    }
}
