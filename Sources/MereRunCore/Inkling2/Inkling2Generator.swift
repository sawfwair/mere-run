import Foundation
import MereRunEnvironment
import MLX
import MLXRandom
import MereRunInkling2Model
@preconcurrency import Tokenizers

public actor Inkling2Generator: ChatGenerator {
    var model: Inkling2Model?
    var tokenizer: (any Tokenizer)?
    var format: Inkling2Format?
    var loadedRoot: String?
    private var dspark: Inkling2DSpark?
    private var lastDSparkStats: Inkling2DSparkStats?
    let prefixKVCacheConfigured: Bool
    /// Raw completions branch from shared prefixes, so their first request turns prefix reuse on.
    var rawCompletionPrefixReuse = false
    var prefixKVCacheEnabled: Bool { prefixKVCacheConfigured || rawCompletionPrefixReuse }
    var prefixKVCache: [Inkling2PrefixKVCacheKey: Inkling2PrefixKVCacheEntry] = [:]
    var prefixKVCacheHits = 0
    var prefixKVCacheMisses = 0
    var prefixKVCacheStores = 0
    var prefixKVCacheReusedTokens = 0
    /// Vision features of recent images by pixel marker, so an agent's screenshots are encoded once.
    var imageFeatureCache: [Int: MLXArray] = [:]
    var imageFeatureOrder: [Int] = []

    public init(prefixKVCacheEnabled: Bool = MereRunEnvironmentSwitch.isEnabled("MERERUN_INKLING2_PREFIX_KV_CACHE", default: false)) {
        self.prefixKVCacheConfigured = prefixKVCacheEnabled
    }

    public func dsparkStats() -> Inkling2DSparkStats? { lastDSparkStats }

    public func prepare(modelPath: String?, progressHandler: (@Sendable (ChatProgress) -> Void)? = nil) async throws {
        try await MLXRequestStreams.withStream(isolation: self) { try await ensureLoaded(modelPath, progress: progressHandler) }
    }

    func ensureLoaded(_ modelPath: String?, progress: (@Sendable (ChatProgress) -> Void)?) async throws {
        guard let modelPath else { throw ChatRequestIssue("model", "install Inkling 2 or pass its original checkpoint directory") }
        let root = URL(fileURLWithPath: modelPath).standardizedFileURL
        if loadedRoot == root.path { return }
        unload()
        progress?(ChatProgress(stage: .loadingModel, message: "Opening native Inkling 2 checkpoint"))
        let config = try Inkling2Configuration.decode(Data(contentsOf: root.appendingPathComponent("config.json")))
        let loopCDKey = "MERERUN_INKLING2_LOOPCD_STRENGTH"
        guard let loopCDStrength = Float(ProcessInfo.processInfo.environment[loopCDKey] ?? "0") else {
            throw Inkling2Error.invalid("invalid \(loopCDKey)")
        }
        let loadedFormat = try Inkling2Format.load(root: root, modelType: config.modelType, eosTokenID: config.eosTokenId)
        let weights = try Inkling2Weights(root: root)
        let loaded = try Inkling2Model(config: config, weights: weights, loopCDStrength: loopCDStrength)
        let loadedTokenizer = try await AutoTokenizer.from(modelFolder: root)
        try Task.checkCancellation()
        model = loaded
        tokenizer = loadedTokenizer
        format = loadedFormat
        loadedRoot = root.path
    }

    public func unload() {
        model = nil; tokenizer = nil; format = nil; loadedRoot = nil
        dspark = nil; lastDSparkStats = nil
        resetPrefixKVCache()
        imageFeatureCache.removeAll(); imageFeatureOrder.removeAll()
        Memory.clearCache()
    }

    public func chat(_ request: ChatRequest, progressHandler: (@Sendable (ChatProgress) -> Void)?) async throws -> ChatResponse {
        try await chat(request, modelPath: loadedRoot, progressHandler: progressHandler)
    }

    public func chat(_ request: ChatRequest, modelPath: String?, progressHandler: (@Sendable (ChatProgress) -> Void)? = nil) async throws -> ChatResponse {
        var retries = 0
        while true {
            let attempt = try await generate(request, modelPath: modelPath, progressHandler: progressHandler)
            if retries < Self.emptyReplyRetries(), Self.isEmptyToolReply(request, attempt) {
                retries += 1
                progressHandler?(ChatProgress(stage: .generating, message: "Retrying generation"))
                continue
            }
            if request.showThinking, let reasoning = attempt.reasoning {
                progressHandler?(ChatProgress(stage: .generating, event: .reasoning(reasoning)))
            }
            progressHandler?(ChatProgress(stage: .generating, event: .text(attempt.text)))
            return attempt.response
        }
    }

    /// One generated reply, before its reasoning and text are reported.
    struct Attempt {
        var response: ChatResponse
        var reasoning: String?
        var text: String
    }

    /// Inkling 2 sometimes ends a tool-using turn right after its reasoning, with no text and no tool
    /// call. An agent reads that as the end of its task, so a sampled request with tools resamples it.
    static func isEmptyToolReply(_ request: ChatRequest, _ attempt: Attempt) -> Bool {
        guard request.tools?.isEmpty == false, request.temperature > 0, request.seed == nil,
              attempt.response.finishReason == .stop else { return false }
        return attempt.response.toolCalls?.isEmpty != false
            && attempt.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    /// Resamples for an empty tool reply. `MERERUN_INKLING2_EMPTY_REPLY_RETRIES` sets 0 through 5; the default is 2.
    static func emptyReplyRetries(_ environment: [String: String] = ProcessInfo.processInfo.environment) -> Int {
        environment["MERERUN_INKLING2_EMPTY_REPLY_RETRIES"].flatMap(Int.init).map { min(max($0, 0), 5) } ?? 2
    }

    private func generate(_ request: ChatRequest, modelPath: String?, progressHandler: (@Sendable (ChatProgress) -> Void)?) async throws -> Attempt {
        try await MLXRequestStreams.withStream(isolation: self) {
            try ChatRequestResolver.validate(request)
            let cacheMode = request.kvCacheMode ?? .default
            guard !request.requiresJSON, request.noRepeatNgramSize == nil,
                  cacheMode == .default || cacheMode == .auto,
                  request.messages.allSatisfy({ $0.audioUrl == nil && $0.videoUrl == nil }) else {
                throw ChatRequestIssue("request", "Inkling 2 supports text, images and tools with native BF16 caches; constrained JSON and audio/video are unavailable")
            }
            let loadStart = Date()
            let adapterFile: (url: URL, scale: Double)?
            if let lora = request.lora {
                let url = try await LoRAWeightLoader.resolveURL(for: lora)
                switch lora {
                case .local(_, let scale), .remote(_, let scale): adapterFile = (url, scale)
                }
            } else {
                adapterFile = nil
            }
            try await ensureLoaded(modelPath, progress: progressHandler)
            guard let model, let tokenizer, let format else { throw ChatRequestIssue("model", "Inkling 2 is not loaded") }
            let rendered = try format.render(request)
            let rawOptions = request.rawCompletion
            if let rawOptions {
                guard !format.usesChatProtocol else {
                    throw ChatRequestIssue("model", "raw completions need Inkling 2 Mini Base")
                }
                if let issue = rawOptions.validationIssue() { throw issue }
                if rawOptions.loopPasses != nil || rawOptions.passTopLogprobs > 0, model.loopPassCount == nil {
                    throw ChatRequestIssue("loop_passes", "this checkpoint has no looped core")
                }
                rawCompletionPrefixReuse = true
            }
            let separateLastToken = Self.rawCompletionNeedsSeparateLastToken(rawOptions)
            let adapter = try adapterFile.map { try Inkling2MiniLoRALayer.load(from: $0.url, for: model.config, scale: $0.scale) }
            let draft = format.usesChatProtocol ? try draftForRequest(request, model: model) : nil
            let loadSeconds = Date().timeIntervalSince(loadStart)
            if let seed = request.seed { MLXRandom.seed(seed) }
            let context = min(request.maxContextTokens ?? Inkling2Resources.defaultContextLength, model.config.textConfig.modelMaxLength)
            #if os(macOS)
            // As global KV tensors grow, their old buffers are rarely reusable.
            // Share the allocator lease with any concurrent Speed sessions.
            let boundAllocator = !format.usesChatProtocol && model.usePackedExperts
            if boundAllocator { Inkling2Allocator.enter() }
            defer { if boundAllocator { Inkling2Allocator.leave() } }
            #endif
            let prefillStart = Date()
            let prompt = try Inkling2Prompt.prepare(request, tokenizer: tokenizer, rendered: rendered,
                                                    generator: self, model: model)
            guard !prompt.tokens.isEmpty, prompt.tokens.count < context else {
                throw ChatRequestIssue("max-context-tokens", "the complete Inkling 2 prompt must fit with space for output")
            }
            let budget = min(request.maxTokens, context - prompt.tokens.count)
            // Cache keys mark each image's positions with its pixels, so a stored prefix can extend
            // past images and matches only a prompt with the same images.
            let keyTokens = prompt.keyTokens
            let modelRoot = loadedRoot ?? ""
            // A forward of the last token alone must run, so never reuse the whole prompt then.
            let seed = prefixKVCacheSeed(modelPath: modelRoot, speculative: draft != nil, promptTokens: keyTokens,
                                         reusableTokens: keyTokens.count - (separateLastToken ? 1 : 0))
            var checkpoints = semanticPrefixCheckpoints(request, format: format, promptTokens: keyTokens,
                                                        imageMarkers: prompt.imageMarkers, imageCounts: prompt.images.map(\.count))
            if rawOptions != nil {
                checkpoints.formUnion(Self.rawCompletionCheckpoints(total: keyTokens.count, separateLastToken: separateLastToken))
            }
            let probe = rawOptions.map { $0.passTopLogprobs > 0 } == true ? Inkling2LoopProbe() : nil
            let cache = seed?.cache ?? model.makeCache()
            let speculation = draft.map { Inkling2DSparkSession(draft: $0, cache: cache, prefix: seed?.draft) }
            var initial = seed?.logits
            let chunkSize = model.prefillChunkSize(for: prompt.tokens.count)
            var start = seed?.tokenCount ?? 0
            if start > 0 {
                progressHandler?(ChatProgress(stage: .encoding, message: "Reusing \(start) prompt KV tokens"))
            }
            while start < prompt.tokens.count {
                try Task.checkCancellation()
                let end = Self.nextPrefillEnd(processed: start, total: prompt.tokens.count, chunkSize: chunkSize, checkpoints: checkpoints)
                let ids = MLXArray(prompt.tokens[start..<end].map(Int32.init)).reshaped(1, end - start)
                let embedding = try model.embeddings(ids)
                for image in prompt.images {
                    let lo = max(start, image.offset), hi = min(end, image.offset + image.count)
                    if lo < hi {
                        embedding[0, (lo - start)..<(hi - start), 0...] = image.embeddings[(lo - image.offset)..<(hi - image.offset), 0...].asType(embedding.dtype)
                    }
                }
                if !format.usesChatProtocol, end < prompt.tokens.count {
                    try model.prefillCache(embeddings: embedding, cache: cache)
                } else if separateLastToken, let rawOptions,
                          let loop = Self.rawCompletionLoopOptions(rawOptions, probe: probe) {
                    let last = try model.forward(embeddings: embedding, cache: cache, loop: loop)
                    eval([last] + (probe?.passLogits ?? []))
                    initial = last
                } else {
                    initial = try speculation?.prefill(embedding) ?? model.forward(embeddings: embedding, cache: cache, outputDelta: adapter?.callAsFunction)
                    if let initial { eval(initial) }
                }
                // Keep the conversation before the final message and the exact prompt, which the next
                // agent turn extends because the template adds no generation suffix. Both rank equally,
                // so pruning drops the least recently used and keeps the latest turn's exact prompt.
                if checkpoints.contains(end) || (end == prompt.tokens.count && !separateLastToken) {
                    storePrefixKVCache(modelPath: modelRoot, speculative: speculation != nil, promptTokens: keyTokens,
                                       tokenCount: end, cache: cache, draft: speculation?.prefix, priority: .semantic,
                                       logits: format.usesChatProtocol ? nil : initial)
                }
                progressHandler?(ChatProgress(stage: .encoding, message: "Prefilled \(end)/\(prompt.tokens.count) tokens"))
                start = end
                await Task.yield()
            }
            guard let initial else { throw ChatRequestIssue("prompt", "empty prompt") }
            let prefillSeconds = Date().timeIntervalSince(prefillStart)
            let sampling = GenerationConfig(maxTokens: budget, temperature: Float(request.temperature), topK: request.topK ?? 0,
                topP: Float(request.topP), minP: Float(request.minP), repetitionPenalty: Float(request.repetitionPenalty),
                repetitionContextSize: Int.max, presencePenalty: Float(request.presencePenalty), frequencyPenalty: Float(request.frequencyPenalty),
                penaltyPromptTokenCount: prompt.tokens.count)
            var raw = ""
            let eos = format.eosTokens(configured: model.config.eosTokenId,
                                       endSampling: tokenizer.convertTokenToId("<|content_model_end_sampling|>"))
            if let rawOptions {
                let result = try decodeRawCompletion(request, options: rawOptions, context: Inkling2RawCompletionContext(
                    model: model, tokenizer: tokenizer, cache: cache, initial: initial,
                    initialPasses: probe?.passLogits ?? [], sampling: sampling, eos: request.stopOnEOS ? eos : [],
                    budget: budget, available: context - prompt.tokens.count, promptTokens: prompt.tokens
                ), progressHandler: progressHandler)
                return Self.rawCompletionAttempt(result, request: request, promptTokens: prompt.tokens.count,
                                                 loadSeconds: loadSeconds, prefillSeconds: prefillSeconds,
                                                 cacheReadTokens: seed?.tokenCount ?? 0)
            }
            let decoded: AutoregressiveDecodeResult
            if let draft, let speculation {
                let configured = ProcessInfo.processInfo.environment["MERERUN_INKLING2_DSPARK_TOKENS"].flatMap(Int.init)
                let fixedDepth = configured.map { min(max($0, 1), draft.maxProposalCount) }
                    ?? (model.usesSpeedPack && model.usePackedExperts ? min(3, draft.maxProposalCount) : nil)
                let distribution: ((MLXArray) -> MLXArray)? = sampling.temperature == 0 ? nil : { logits in
                    if logits.ndim == 2, sampling.topK > 0 || sampling.topP < 1 || sampling.minP > 0 {
                        return stacked((0..<logits.dim(0)).map {
                            samplingDistribution(logits: logits[$0], config: sampling, previousTokenIndices: nil, banMask: nil)
                        }, axis: 0)
                    }
                    return samplingDistribution(logits: logits, config: sampling, previousTokenIndices: nil, banMask: nil)
                }
                let result = try speculation.decode(initial: initial, budget: budget, eos: request.stopOnEOS ? eos : [],
                                                    fixedDepth: fixedDepth, distribution: distribution)
                lastDSparkStats = Inkling2DSparkStats(rounds: result.rounds, draftedTokens: result.drafted,
                                                    acceptedTokens: result.accepted, depthCounts: result.depthCounts)
                decoded = .init(generatedTokens: result.tokens, decodeSeconds: result.seconds, firstTokenSeconds: result.firstTokenSeconds)
            } else {
                decoded = try AutoregressiveDecodeEngine.decode(
                    .init(initialLogits: initial, generationConfig: sampling, eosTokens: request.stopOnEOS ? eos : [], tokenBudget: budget,
                          historySeedTokens: prompt.tokens, logprobCapture: request.logprobCapture, logprobRegion: request.logprobRegionHint ?? .visible,
                          classifyChatMarkup: format.usesChatProtocol),
                    stepForward: { try model.forward(embeddings: model.embeddings($0), cache: cache, outputDelta: adapter?.callAsFunction) }, decodeToken: { tokenizer.decode(tokens: [$0]) },
                    decodeTokens: { tokenizer.decode(tokens: $0) },
                    emitPiece: { _, piece in raw += piece },
                    shouldContinue: { _, _ in
                        guard !request.stopSequences.isEmpty else { return true }
                        let visible = format.usesChatProtocol ? Inkling2OutputParser.parse(raw).visible : raw
                        return TextGenerationStopSequences.firstMatch(in: visible, sequences: request.stopSequences) == nil
                    }, checkCancellation: { try Task.checkCancellation() })
            }
            let parsed = format.parse(tokenizer.decode(tokens: decoded.generatedTokens), request: request)
            let trimmed = format.trimming(parsed.visible, sequences: request.stopSequences)
            let visible = request.showThinking && parsed.reasoning != nil
                ? "<think>\n\(parsed.reasoning ?? "")\n</think>\n\(trimmed.text)" : trimmed.text
            var response = ChatResponse(response: visible, tokensGenerated: decoded.generatedTokens.count,
                timing: ChatTiming(loadSeconds: loadSeconds, prefillSeconds: prefillSeconds, decodeSeconds: decoded.decodeSeconds,
                    firstTokenSeconds: decoded.firstTokenSeconds, kvCacheMode: .default, prefillKVCache: "bf16", decodeKVCache: "bf16"),
                toolCalls: parsed.toolCalls.isEmpty ? nil : parsed.toolCalls, promptTokens: prompt.tokens.count,
                finishReason: trimmed.matchedSequence != nil ? .stopSequence : (decoded.generatedTokens.count == budget ? .length : .stop),
                reasoningContent: parsed.reasoning, reasoningBlockCount: parsed.reasoning == nil ? 0 : 1, logprobs: decoded.logprobs)
            response.matchedStopSequence = trimmed.matchedSequence
            response.cacheReadTokens = seed?.tokenCount ?? 0
            return Attempt(response: response, reasoning: parsed.reasoning, text: trimmed.text)
        }
    }

    static func usesDSpark(_ request: ChatRequest, modelType: String, packedExperts: Bool, preference: String?) -> Bool {
        guard modelType == "inkling2_loop", request.lora == nil, request.maxTokens > 1,
              request.repetitionPenalty == 1, request.presencePenalty == 0, request.frequencyPenalty == 0,
              !request.logprobCapture.isEnabled, request.stopSequences.isEmpty else { return false }
        if let preference { return preference == "1" }
        return packedExperts && request.temperature > 0 && request.topP == 1
            && (request.topK ?? 0) == 0 && request.minP == 0
    }

    private func draftForRequest(_ request: ChatRequest, model: Inkling2Model) throws -> Inkling2DSpark? {
        lastDSparkStats = nil
        let preference = ProcessInfo.processInfo.environment["MERERUN_INKLING2_DSPARK"]
        guard Self.usesDSpark(request, modelType: model.config.modelType, packedExperts: model.usePackedExperts,
                              preference: preference),
              let loadedRoot else { return nil }
        if let dspark { return dspark }
        let weightsURL = URL(fileURLWithPath: loadedRoot).appendingPathComponent("mtp.safetensors")
        guard FileManager.default.fileExists(atPath: weightsURL.path) else {
            if preference == "1" {
                throw ChatRequestIssue("model", "DSpark requires mtp.safetensors in the Inkling 2 Mini checkpoint directory")
            }
            return nil
        }
        let draft = try Inkling2DSpark(target: model, weightsURL: weightsURL)
        dspark = draft
        return draft
    }
}

public struct Inkling2DSparkStats: Sendable {
    public let rounds: Int
    public let draftedTokens: Int
    public let acceptedTokens: Int
    public let depthCounts: [Int: Int]
}
