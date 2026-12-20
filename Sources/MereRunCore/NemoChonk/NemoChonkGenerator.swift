import Foundation
import MereRunEnvironment
import MLX
import MLXRandom
import MereRunNemoChonkModel

public actor NemoChonkGenerator: ChatGenerator {
    private enum Backend {
        case mlx(NemoChonkModel)
        #if os(macOS) && arch(arm64)
        case metal(NemoMetalDecoder)
        #endif

        func step(_ token: MLXArray, cache: NemoChonkCache) throws -> MLXArray {
            switch self {
            case .mlx(let model): return try model.forward(model.embed(token), cache: cache)
            #if os(macOS) && arch(arm64)
            case .metal(let decoder): return try decoder.step(token.item(Int.self))
            #endif
            }
        }
    }

    private var loaded: (root: URL, tokenizer: NemoChonkTokenizer, backend: Backend, metal: Bool)?
    #if os(macOS) && arch(arm64)
    private let mtp = NemoChonkGenerator.usesMTP()

    static func usesMTP(environment: [String: String] = ProcessInfo.processInfo.environment) -> Bool {
        MereRunEnvironmentSwitch.isEnabled("MERERUN_NEMOCHONK_MTP", default: true, environment: environment)
    }

    static func usesMetal(supported: Bool, totalTokens: Int,
                          environment: [String: String] = ProcessInfo.processInfo.environment) -> Bool {
        supported && totalTokens <= NemoMetalDecoder.capacity
            && MereRunEnvironmentSwitch.isEnabled("MERERUN_NEMOCHONK_NATIVE_METAL", default: true, environment: environment)
    }
    #endif

    private func wantsMetal(totalTokens: Int = 0) -> Bool {
        #if os(macOS) && arch(arm64)
        return Self.usesMetal(supported: NemoMetalDecoder.supported, totalTokens: totalTokens)
        #else
        return false
        #endif
    }

    private let prefixKVCacheEnabled: Bool
    private var document: NemoChonkPrompt.Document?
    private var hits = 0
    private var misses = 0
    private var stores = 0
    private var reused = 0

    public init(prefixKVCacheEnabled: Bool = MereRunEnvironmentSwitch.isEnabled("MERERUN_NEMOCHONK_PREFIX_KV_CACHE", default: false)) {
        self.prefixKVCacheEnabled = prefixKVCacheEnabled
    }

    func runtimePrefixKVCacheStats() async -> PrefixKVCacheStats? {
        #if os(macOS) && arch(arm64)
        let stored: Int
        if case .metal(let decoder) = loaded?.backend { stored = decoder.cachedTokens }
        else { stored = 0 }
        return PrefixKVCacheStats(enabled: prefixKVCacheEnabled && (loaded?.metal ?? wantsMetal()),
                                  entries: stored > 0 ? 1 : 0, maxEntries: 1, hits: hits, misses: misses,
                                  storedPrefixes: stores, reusedTokens: reused, storedTokens: stored)
        #else
        return nil
        #endif
    }

    private func load(_ path: String?, _ progress: (@Sendable (ChatProgress) -> Void)?,
                      tokenizer: NemoChonkTokenizer? = nil, useMetal: Bool? = nil) throws {
        guard let path else {
            throw ChatRequestIssue("model", "Run 'mere.run model pull \(NemoChonkResources.modelID)' or pass the original checkpoint directory.")
        }
        let root = URL(fileURLWithPath: path).standardizedFileURL
        let metal = useMetal ?? wantsMetal()
        if loaded?.root == root && loaded?.metal == metal { return }
        try Task.checkCancellation()
        unload()
        let codec = try tokenizer ?? NemoChonkTokenizer(root: root)
        #if os(macOS) && arch(arm64)
        if metal {
            let mode = mtp ? "Metal + MTP" : "Metal"
            progress?(ChatProgress(stage: .loadingModel, message: "Loading NemoChonk Nano Preview (\(mode))"))
            loaded = (root, codec, .metal(try NemoMetalDecoder(root: root, draft: mtp)), true)
            return
        }
        #endif
        progress?(ChatProgress(stage: .loadingModel, message: "Loading NemoChonk Nano Preview (MLX)"))
        loaded = (root, codec, .mlx(try NemoChonkModel(root: root)), false)
    }

    public func prepare(modelPath: String?, progressHandler: (@Sendable (ChatProgress) -> Void)?) async throws {
        try await MLXRequestStreams.withStream(isolation: self) {
            try load(modelPath, progressHandler)
        }
    }

    public func unload() {
        loaded = nil
        document = nil
        hits = 0
        misses = 0
        stores = 0
        reused = 0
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
        let previous = loaded?.root == root && request.prefixCachePolicy == nil ? document : nil
        let prompt = try NemoChonkPrompt(request, tokenizer: tokenizer, previous: previous)
        return try ChatPreparedPrompt(tokens: prompt.tokens, contextLimit: context(request))
    }

    public func chat(_ request: ChatRequest, progressHandler: (@Sendable (ChatProgress) -> Void)?) async throws -> ChatResponse {
        try await chat(request, modelPath: loaded?.root.path, progressHandler: progressHandler)
    }

    public func chat(_ request: ChatRequest, modelPath: String?,
                     progressHandler: (@Sendable (ChatProgress) -> Void)?) async throws -> ChatResponse {
        try await MLXRequestStreams.withStream(isolation: self) {
            let start = Date()
            guard let modelPath else { throw ChatRequestIssue("model", "NemoChonk requires a checkpoint directory.") }
            let root = URL(fileURLWithPath: modelPath).standardizedFileURL
            let tokenizer: NemoChonkTokenizer
            if let loaded, loaded.root == root { tokenizer = loaded.tokenizer }
            else { tokenizer = try NemoChonkTokenizer(root: root) }
            if let seed = request.seed { MLXRandom.seed(seed) }
            let previous = loaded?.root == root && request.prefixCachePolicy == nil ? document : nil
            let prompt = try NemoChonkPrompt(request, tokenizer: tokenizer, previous: previous)
            let n = prompt.tokens.count
            let budget = min(request.maxTokens, context(request) - n)
            guard budget > 0 else { throw ChatRequestIssue("context-size", "Leave room for output after \(n) prompt tokens.") }
            let metal = wantsMetal(totalTokens: n + budget)
            try load(modelPath, progressHandler, tokenizer: tokenizer, useMetal: metal)
            guard let backend = loaded?.backend else { throw ChatRequestIssue("model", "NemoChonk is not loaded.") }
            let loadTime = Date().timeIntervalSince(start)
            let prefill = Date()
            let cache = NemoChonkCache()
            var readTokens = 0
            var writtenTokens = 0
            var logits: MLXArray?
            switch backend {
            case .mlx(let model):
                let embeddings = try prompt.embeddings(model)
                for i in stride(from: 0, to: n, by: 32) {
                    let end = min(n, i + 32)
                    let output = try model.forward(embeddings[i..<end], cache: cache, logits: end == n)
                    if end == n { logits = output }
                }
            #if os(macOS) && arch(arm64)
            case .metal(let decoder):
                document = nil
                logits = try decoder.prefill(prompt.tokens, images: prompt.images, limit: n + budget, speculate: mtp,
                                             reusePrefix: prefixKVCacheEnabled && request.prefixCachePolicy == nil,
                                             documentEnd: prompt.document?.end)
                if decoder.cachedTokens > 0 {
                    document = prompt.document
                    readTokens = decoder.reusedTokens
                    writtenTokens = decoder.cachedTokens - readTokens
                    if readTokens > 0 { hits += 1 } else { misses += 1 }
                    if writtenTokens > 0 { stores += 1 }
                    reused += readTokens
                }
            #endif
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
            var channels = NativeChatContentStream(initialReasoning: false, parseTools: false)
            let result = try AutoregressiveDecodeEngine.decode(
                .init(initialLogits: logits, generationConfig: sampling, eosTokens: request.stopOnEOS ? [2] : [],
                      tokenBudget: budget, historySeedTokens: prompt.tokens, logprobCapture: request.logprobCapture,
                      logprobRegion: request.logprobRegionHint ?? .visible),
                stepForward: { try backend.step($0, cache: cache) },
                decodeToken: { tokenizer.decode([$0]) },
                decodeTokens: { ids in
                    output = tokenizer.response(ids)
                    let text = TextGenerationStopSequences.trimming(output, sequences: request.stopSequences).text
                    return request.showThinking ? text : ChatReasoningMarkup.splitThinkBlocks(in: text).visibleContent
                },
                emitPiece: { _, text in
                    progressHandler?(ChatProgress(stage: .generating, message: text))
                    for event in channels.append(text) { progressHandler?(.init(stage: .generating, event: event)) }
                },
                shouldContinue: { _, _ in
                    TextGenerationStopSequences.trimming(output, sequences: request.stopSequences).matchedSequence == nil
                },
                checkCancellation: { try Task.checkCancellation() })
            for event in channels.append("", final: true) { progressHandler?(.init(stage: .generating, event: event)) }
            let trimmed = TextGenerationStopSequences.trimming(output, sequences: request.stopSequences)
            let calls = NemoChonkPrompt.toolCalls(result.generatedTokens, tokenizer: tokenizer, request: request)
            var response = ChatResponse(
                generatedText: trimmed.text, tokensGenerated: result.generatedTokens.count, showThinking: request.showThinking,
                timing: ChatTiming(loadSeconds: loadTime, prefillSeconds: prefillTime, decodeSeconds: result.decodeSeconds,
                                   firstTokenSeconds: result.firstTokenSeconds, kvCacheMode: .default,
                                   prefillKVCache: "bf16", decodeKVCache: "bf16",
                                   prefillTokensPerSecond: prefillTime > 0 ? Double(n - readTokens) / prefillTime : nil,
                                   decodeTokensPerSecond: result.decodeSeconds > 0
                                       ? Double(result.generatedTokens.count) / result.decodeSeconds : nil),
                toolCalls: calls.isEmpty ? nil : calls, promptTokens: n,
                finishReason: trimmed.matchedSequence != nil ? .stopSequence : (result.generatedTokens.count == budget ? .length : .stop),
                logprobs: result.logprobs)
            response.cacheReadTokens = readTokens
            response.cacheCreationTokens = writtenTokens
            return response
        }
    }
}
