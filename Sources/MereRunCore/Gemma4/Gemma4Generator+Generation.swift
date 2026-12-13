import Foundation
import MLX
import MLXNN

extension Gemma4Generator {
    func generate(
        _ request: ChatRequest,
        progressHandler: (@Sendable (ChatProgress) -> Void)?,
        maxContextLength: Int
    ) async throws -> ChatResponse {
        guard let model, let tokenizerAndTemplate, let loadedConfig else {
            throw Gemma4Error.modelNotLoaded
        }
        let fallbackKVCacheQuantization = try self.kvCacheQuantization.validated()

        let requestedContextLength = request.maxContextTokens ?? maxContextLength
        guard requestedContextLength > 0 else {
            throw Gemma4Error.unsupportedConfiguration("maxContextTokens must be greater than zero.")
        }
        if let noRepeatNgramSize = request.noRepeatNgramSize, noRepeatNgramSize < 1 {
            throw Gemma4Error.unsupportedConfiguration("noRepeatNgramSize must be greater than zero.")
        }
        let effectiveContext = min(
            maxContextLength,
            requestedContextLength,
            sovOmniConfig == nil ? loadedConfig.textConfig.maxPositionEmbeddings : tokenizerAndTemplate.maxLength
        )
        let prefillStart = Date()
        let messages = NativeChatToolPolicy.requestMessages(request)
        let imageReferences = messages.compactMap { message -> String? in
            guard let imageURL = message.imageUrl?.trimmingCharacters(in: .whitespacesAndNewlines),
                  !imageURL.isEmpty else {
                return nil
            }
            return imageURL
        }
        let imageBatch: Gemma4UnifiedImageBatch?
        if imageReferences.isEmpty || medGemma2 != nil {
            imageBatch = nil
        } else {
            guard let visionConfig = loadedConfig.visionConfig,
                  loadedConfig.imageTokenId != nil,
                  loadedConfig.boiTokenId != nil,
                  loadedConfig.eoiTokenId != nil else {
                throw Gemma4Error.unsupportedConfiguration("This Gemma4 model does not support image inputs.")
            }
            guard model is Gemma4UnifiedCausalLM else {
                throw Gemma4Error.unsupportedConfiguration("Image inputs require \(Gemma4Resources.visionTwelveBModelId).")
            }
            imageBatch = try Gemma4UnifiedImageProcessor.makeBatch(
                imageReferences: imageReferences,
                visionConfig: visionConfig
            )
        }
        let hasMedGemmaMedia = medGemma2 != nil && messages.contains {
            $0.imageUrl != nil || $0.audioUrl != nil || $0.videoUrl != nil
        }
        let hasAcousticPrefix = sovOmniConfig == nil && !request.audioSoftTokens.isEmpty
        if hasAcousticPrefix && imageBatch != nil {
            throw Gemma4Error.unsupportedConfiguration("Combining image inputs with acoustic prefix soft tokens is not supported.")
        }
        let audioPrompt = try sovOmniConfig.map {
            try SOVOmniPrompt(messages: messages, request: request, tokenizer: tokenizerAndTemplate,
                              config: $0, context: effectiveContext)
        }
        let unifiedAudioPrompt: Gemma4UnifiedAudioPrompt?
        if sovOmniConfig == nil, medGemma2 == nil, !hasAcousticPrefix, messages.contains(where: { $0.audioUrl != nil }) {
            guard model is Gemma4TextCausalLM, let frontend = loadedConfig.unifiedAudioConfig else {
                throw ChatRequestIssue("audio", "This Gemma4 checkpoint does not support direct audio inputs.")
            }
            unifiedAudioPrompt = try Gemma4UnifiedAudioPrompt(
                messages: messages, request: request, tokenizer: tokenizerAndTemplate,
                config: loadedConfig, frontend: frontend, context: effectiveContext
            )
        } else {
            unifiedAudioPrompt = nil
        }
        var promptTokens = try audioPrompt?.tokens ?? unifiedAudioPrompt?.tokens ?? tokenizerAndTemplate.encodeForGeneration(
            messages: messages,
            tools: NativeChatToolPolicy.templateTools(request),
            addGenerationPrompt: true,
            includeThinking: request.showThinking,
            maxLength: effectiveContext,
            truncate: !hasMedGemmaMedia,
            renderAudio: hasAcousticPrefix,
            includeAudioVideo: hasMedGemmaMedia
        )
        var medGemmaAttachments: [MedGemma2Checkpoint.Attachment] = []
        if hasMedGemmaMedia, let medGemma2 {
            let expanded = try medGemma2.expand(
                prompt: promptTokens, messages: messages, config: loadedConfig, tokenizer: tokenizerAndTemplate
            )
            guard expanded.tokens.count <= effectiveContext else {
                throw Gemma4Error.unsupportedConfiguration("The MedGemma prompt and media exceed the context limit of \(effectiveContext) tokens.")
            }
            promptTokens = expanded.tokens
            medGemmaAttachments = expanded.attachments
        }
        if hasAcousticPrefix {
            guard let audioTokenId = loadedConfig.audioTokenId,
                  let boaTokenId = loadedConfig.boaTokenId,
                  let eoaTokenId = loadedConfig.eoaTokenId else {
                throw Gemma4Error.unsupportedConfiguration("Gemma4 acoustic prefix expansion requires audio, boa, and eoa token IDs.")
            }
            promptTokens = try Gemma4AcousticPrefixPrompt.expandedPromptTokens(
                promptTokens,
                softTokenCounts: request.audioSoftTokens.map(\.tokenCount),
                audioTokenId: audioTokenId,
                boaTokenId: boaTokenId,
                eoaTokenId: eoaTokenId
            )
        }
        if let imageBatch {
            guard let imageTokenId = loadedConfig.imageTokenId,
                  let boiTokenId = loadedConfig.boiTokenId,
                  let eoiTokenId = loadedConfig.eoiTokenId else {
                throw Gemma4Error.unsupportedConfiguration("Gemma4 unified prompt expansion requires image token IDs.")
            }
            promptTokens = try Gemma4UnifiedImageProcessor.expandedPromptTokens(
                promptTokens,
                softTokenCounts: imageBatch.softTokenCounts,
                imageTokenId: imageTokenId,
                boiTokenId: boiTokenId,
                eoiTokenId: eoiTokenId
            )
        }
        if promptTokens.count > effectiveContext {
            promptTokens = Array(promptTokens.suffix(effectiveContext))
        }
        if !hasMedGemmaMedia, audioPrompt == nil, unifiedAudioPrompt == nil, !hasAcousticPrefix, let prepared = request.preparedPrompt {
            promptTokens = prepared.tokens
        }
        let effectiveKVCacheMode = request.kvCacheMode ?? .default
        let kvCacheQuantization = try effectiveKVCacheMode.gemma4Quantization(
            fallback: fallbackKVCacheQuantization,
            promptTokenCount: promptTokens.count
        ).validated()
        let prefillKVCacheQuantization = prefillQuantization(for: kvCacheQuantization)

        let hasTools = request.tools?.isEmpty == false
        let eosSet = request.stopOnEOS
            ? Set(
                loadedConfig.eosTokenIds
                    + tokenizerAndTemplate.stopTokenIds(withTools: hasTools, parallelToolCalls: request.parallelToolCalls)
            )
            : []
        var generationConfig = GenerationConfig(
            maxTokens: request.maxTokens,
            temperature: Float(request.temperature),
            topK: sovOmniConfig == nil ? 0 : request.topK ?? 64,
            topP: Float(request.topP),
            minP: Float(request.minP),
            repetitionPenalty: sovOmniConfig == nil ? 1.05 : nil,
            repetitionContextSize: 64
        )
        // Multimodal marker IDs are prompt-only control tokens. They can appear
        // in VLM prefill, but assistant decode must never emit them as content.
        generationConfig.bannedTokens = Self.multimodalDecodeBannedTokens(
            imageTokenId: loadedConfig.imageTokenId,
            audioTokenId: sovOmniConfig?.audioTokenIndex ?? loadedConfig.audioTokenId,
            videoTokenId: loadedConfig.videoTokenId,
            boiTokenId: loadedConfig.boiTokenId,
            boaTokenId: loadedConfig.boaTokenId,
            eoiTokenId: loadedConfig.eoiTokenId,
            eoaTokenId: loadedConfig.eoaTokenId,
            excluding: eosSet
        )

        let usePrefixKVCache = imageBatch == nil && medGemmaAttachments.isEmpty && !hasAcousticPrefix
            && audioPrompt?.audio.isEmpty != false && unifiedAudioPrompt == nil
        let prefixSeed = usePrefixKVCache ? prefixKVCacheSeed(
            modelPath: loadedModelPath ?? "",
            quantization: kvCacheQuantization,
            promptTokens: promptTokens
        ) : nil
        let prefixCheckpoints = usePrefixKVCache ? semanticPrefixCheckpoints(
            tokenizerAndTemplate: tokenizerAndTemplate,
            messages: messages,
            tools: NativeChatToolPolicy.templateTools(request),
            includeThinking: request.showThinking,
            promptTokens: promptTokens,
            maxContextLength: effectiveContext
        ) : []
        var mtpReason = Gemma4MTPPolicy.activationReason(
            assistant: mtpModel,
            promptTokenCount: promptTokens.count,
            generationConfig: generationConfig,
            prefixSeedWasUsed: prefixSeed != nil
        )
        if continuousBatchingEnabled, mtpReason == nil {
            mtpReason = "continuous batching"
        }
        if request.requiresJSON, mtpReason == nil {
            // Speculative drafting verifies tokens against the unconstrained
            // distribution; JSON-constrained decoding must stay on the serial path.
            mtpReason = "json constrained decoding"
        }
        if request.noRepeatNgramSize != nil, mtpReason == nil {
            mtpReason = "no-repeat n-gram decoding"
        }
        if unifiedAudioPrompt != nil, mtpReason == nil { mtpReason = "audio prefill" }
        if hasAcousticPrefix, mtpReason == nil {
            mtpReason = "acoustic prefix prefill"
        }
        if request.logprobCapture.isEnabled, mtpReason == nil {
            mtpReason = "logprobs"
        }
        let useMTP = mtpReason == nil
        let layerCaches = try prefixSeed?.caches ?? makeLayerCaches(
            model: model,
            quantization: prefillKVCacheQuantization
        )
        let prefillResult: Gemma4PrefillResult
        if let audioPrompt, !audioPrompt.audio.isEmpty, let sovOmniCheckpoint, let sovOmniConfig {
            prefillResult = try await sovOmniPrefill(
                prompt: audioPrompt, checkpoint: sovOmniCheckpoint, config: sovOmniConfig,
                cache: layerCaches, progress: progressHandler
            )
        } else if !medGemmaAttachments.isEmpty, let textModel = model as? Gemma4TextCausalLM {
            try Task.checkCancellation()
            progressHandler?(ChatProgress(stage: .encoding, message: "Prefilling \(promptTokens.count) multimodal tokens"))
            let logits = try textModel.prefillMedia(
                tokens: promptTokens,
                media: medGemmaAttachments.map { ($0.tokenID, $0.embeddings) },
                visionTokenIDs: Set([loadedConfig.imageTokenId, loadedConfig.videoTokenId].compactMap { $0 }),
                cache: layerCaches
            )
            MLX.eval(logits)
            prefillResult = Gemma4PrefillResult(logits: logits, hidden: nil, sharedKVStates: [:])
        } else if let unifiedAudioPrompt, let model = model as? Gemma4TextCausalLM,
                  let frontend = loadedConfig.unifiedAudioConfig, let marker = loadedConfig.audioTokenId {
            let projector = try unifiedAudioProjection(frontend: frontend, hiddenSize: loadedConfig.textConfig.hiddenSize)
            let clips = try unifiedAudioPrompt.audio.map { samples in
                try Task.checkCancellation()
                return projector(frontend.frames(from: samples))
            }
            prefillResult = try await audioEmbeddingPrefill(
                tokens: promptTokens, audio: concatenated(clips, axis: 1), marker: marker, model: model,
                cache: layerCaches, maskPerLayerAudioIDs: true
            )
        } else if hasAcousticPrefix {
            guard let audioTokenId = loadedConfig.audioTokenId else {
                throw Gemma4Error.unsupportedConfiguration("Gemma4 acoustic prefix prefill requires audio_token_id.")
            }
            prefillResult = try await acousticPrefixPrefill(
                model: model,
                promptTokens: promptTokens,
                audioSoftTokens: request.audioSoftTokens,
                audioTokenId: audioTokenId,
                cache: layerCaches,
                progressHandler: progressHandler
            )
        } else if let imageBatch {
            guard let unifiedModel = model as? Gemma4UnifiedCausalLM,
                  let imageTokenId = loadedConfig.imageTokenId else {
                throw Gemma4Error.unsupportedConfiguration("Gemma4 unified prefill requires a unified runtime model.")
            }
            prefillResult = try await unifiedPrefill(
                model: unifiedModel,
                promptTokens: promptTokens,
                imageBatch: imageBatch,
                imageTokenId: imageTokenId,
                cache: layerCaches,
                captureSpeculation: useMTP,
                progressHandler: progressHandler
            )
        } else {
            prefillResult = try await chunkedPrefill(
                model: model,
                promptTokens: promptTokens,
                cache: layerCaches,
                startIndex: prefixSeed?.tokenCount ?? 0,
                existingLogits: prefixSeed?.logits,
                modelPath: loadedModelPath ?? "",
                quantization: kvCacheQuantization,
                checkpointTokenCounts: prefixCheckpoints,
                captureSpeculation: useMTP,
                progressHandler: progressHandler
            )
        }

        let prefillSeconds = Date().timeIntervalSince(prefillStart)
        let preparedCaches = try prepareLayerCachesForDecode(
            layerCaches,
            quantization: kvCacheQuantization,
            progressHandler: progressHandler
        )
        let tokenBudget = max(0, min(request.maxTokens, effectiveContext - promptTokens.count))
        let mtpSharedKVStates = useMTP
            ? collectSharedKVStatesForMTP(config: loadedConfig.textConfig, caches: preparedCaches.caches)
            : [:]
        if useMTP, mtpSharedKVStates.isEmpty {
            mtpReason = "shared KV unavailable"
        }
        let mtpTemplate = Gemma4MTPStats(
            available: mtpModel != nil,
            enabled: Gemma4MTPPolicy.enabled(),
            active: useMTP && mtpReason == nil,
            assistantModelPath: loadedMTPModelPath,
            reason: mtpReason,
            blockSize: mtpModel.map { Gemma4MTPPolicy.blockSize(configured: $0.config.blockSize) } ?? 0,
            threshold: Gemma4MTPPolicy.promptThreshold()
        )
        lastMTPStats = mtpTemplate

        progressHandler?(.init(stage: .encoding, event: .usage(input: promptTokens.count, output: 0, cacheRead: 0, cacheWrite: 0)))
        progressHandler?(ChatProgress(stage: .generating, message: ""))

        let outputObserver = NativeChatOutputObserver(initialReasoning:
            tokenizerAndTemplate.decode(tokens: promptTokens).trimmingCharacters(in: .whitespacesAndNewlines)
                .hasSuffix("<|channel>thought"), parseTools: hasTools)
        let decodeProgress: @Sendable (ChatProgress) -> Void = { progress in
            outputObserver.observe(progress, handler: progressHandler)
        }
        let decodeResult: Gemma4BatchedDecodeResult
        var capturedLogprobs: ChatLogprobDiagnostics?
        if let constraint = request.outputConstraint {
            let result = try schemaConstrainedDecode(
                constraint: constraint, initialLogits: prefillResult.logits, sampling: generationConfig,
                eos: eosSet, budget: tokenBudget, history: promptTokens,
                decode: { tokenizerAndTemplate.decode(tokens: $0) },
                forward: { model.forward(inputIds: MLXArray([Int32($0)]).reshaped(1, 1), cache: preparedCaches.caches) },
                progress: progressHandler
            )
            decodeResult = Gemma4BatchedDecodeResult(generatedTokens: result.tokens, decodeSeconds: result.decodeSeconds,
                firstTokenSeconds: result.firstTokenSeconds, mtpStats: mtpTemplate)
        } else if request.logprobCapture.isEnabled {
            let result = try AutoregressiveDecodeEngine.decode(
                .init(
                    initialLogits: prefillResult.logits,
                    generationConfig: generationConfig,
                    eosTokens: eosSet,
                    tokenBudget: tokenBudget,
                    historySeedTokens: promptTokens,
                    logprobCapture: request.logprobCapture,
                    logprobRegion: request.logprobRegionHint ?? .visible
                ),
                stepForward: { model.forward(inputIds: $0, cache: preparedCaches.caches) },
                decodeToken: { tokenizerAndTemplate.decode(token: $0) },
                decodeTokens: { tokenizerAndTemplate.decode(tokens: $0) },
                emitPiece: { _, piece in decodeProgress(ChatProgress(stage: .generating, message: piece)) },
                checkCancellation: { try Task.checkCancellation() }
            )
            capturedLogprobs = result.logprobs
            decodeResult = Gemma4BatchedDecodeResult(
                generatedTokens: result.generatedTokens,
                decodeSeconds: result.decodeSeconds,
                firstTokenSeconds: result.firstTokenSeconds,
                mtpStats: mtpTemplate
            )
        } else {
            decodeResult = try await decodeTokens(
                model: model,
                tokenizerAndTemplate: tokenizerAndTemplate,
                initialLogits: prefillResult.logits,
                layerCaches: preparedCaches.caches,
                eosSet: eosSet,
                generationConfig: generationConfig,
                tokenBudget: tokenBudget,
                promptTokens: promptTokens,
                mtpModel: mtpTemplate.active ? mtpModel : nil,
                prefillHidden: mtpTemplate.active ? prefillResult.hidden : nil,
                sharedKVStates: mtpTemplate.active ? mtpSharedKVStates : [:],
                prefillTokenCount: promptTokens.count,
                mtpStatsTemplate: mtpTemplate,
                jsonConstrained: request.requiresJSON,
                noRepeatNgramSize: request.noRepeatNgramSize,
                progressHandler: decodeProgress
            )
        }
        lastMTPStats = decodeResult.mtpStats ?? mtpTemplate
        let generated = decodeResult.generatedTokens
        let decodedRaw = tokenizerAndTemplate.decode(tokens: generated)
        let calls = request.outputConstraint == nil && hasTools ? try Gemma4ToolParser.validatedToolCalls(decodedRaw, tools: request.tools ?? [], parallel: request.parallelToolCalls) : []
        let events = request.outputConstraint != nil ? [] : outputObserver.finish(decodedRaw, handler: progressHandler)
        let decoded = Self.cleanedResponse(decodedRaw, showThinking: request.showThinking).trimmingCharacters(in: .whitespacesAndNewlines)
        let reasoning = events.compactMap { if case .reasoning(let text) = $0 { return text }; return nil }.joined()

        var response = ChatResponse(
            response: decoded,
            tokensGenerated: generated.count,
            timing: ChatTiming(
                loadSeconds: 0,
                prefillSeconds: prefillSeconds,
                cacheConversionSeconds: preparedCaches.conversionSeconds,
                decodeSeconds: decodeResult.decodeSeconds,
                firstTokenSeconds: decodeResult.firstTokenSeconds,
                kvCacheMode: effectiveKVCacheMode,
                prefillKVCache: prefillKVCacheQuantization.statusDescription,
                decodeKVCache: kvCacheQuantization.statusDescription,
                prefillTokensPerSecond: prefillSeconds > 0
                    ? Double(max(0, promptTokens.count - (prefixSeed?.tokenCount ?? 0))) / prefillSeconds
                    : nil,
                decodeTokensPerSecond: decodeResult.decodeSeconds > 0
                    ? Double(generated.count) / decodeResult.decodeSeconds
                    : nil
            ),
            toolCalls: calls.isEmpty ? nil : calls,
            promptTokens: promptTokens.count,
            finishReason: generated.count >= tokenBudget ? .length : .stop,
            reasoningContent: reasoning.isEmpty ? nil : reasoning,
            logprobs: capturedLogprobs
        )
        response.generationEvents = events
        return try request.outputConstraint?.finish(response, raw: decodedRaw, tools: request.tools ?? []) ?? response
    }
}
