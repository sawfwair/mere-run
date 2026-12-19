import Foundation
import Hub
import Tokenizers
#if canImport(CoreML) && os(macOS) && arch(arm64)
@preconcurrency import CoreML
#endif

/// Native Apple Neural Engine runner for PolyAI's Dialog-DCN-1 1.7B Core ML port
/// (`typealias/Dialog-DCN-1-1.7B-CoreML`). Runs 100% on `CPU_AND_NE` with zero Metal GPU contention.
public final class DialogDCNModel: @unchecked Sendable {
    public let rootURL: URL
    public let variant: DialogDCNVariant
    public let metadata: DialogDCNMetadata
    public let hiddenDim: Int
    public let vocabSize: Int

    private let variantURL: URL
    private let tokenizer: any Tokenizer
    private let embedTable: DialogDCNNpyArray
    private let headWeights: [Float]
    private let headRows: Int
    private let melFrontend: DialogDCNMelSpectrogram
    private var suffixCache: [String: [Int]] = [:]

    #if canImport(CoreML) && os(macOS) && arch(arm64)
    private let audioModel: MLModel
    private var lmCache: [String: MLModel] = [:]
    #endif

    /// Loads Dialog-DCN-1 Core ML weights and optionally preloads common sequence-length buckets.
    public init(
        root: URL,
        variant: DialogDCNVariant = .faithful,
        preloadLengths: [Int] = [256, 384, 512]
    ) throws {
        self.rootURL = root
        self.variant = variant
        let variantDir = root.appendingPathComponent(variant.rawValue, isDirectory: true)
        self.variantURL = variantDir

        let metaURL = variantDir.appendingPathComponent("meta.json")
        guard FileManager.default.fileExists(atPath: metaURL.path) else {
            throw DialogDCNError.missingFile(metaURL.path)
        }
        let meta = try JSONDecoder().decode(DialogDCNMetadata.self, from: Data(contentsOf: metaURL))
        guard !meta.lengths.isEmpty, meta.chunks > 0, meta.headDim > 0 else {
            throw DialogDCNError.invalidCheckpoint("Invalid meta.json values in \(metaURL.path).")
        }
        self.metadata = meta

        let embedURL = root.appendingPathComponent("embed_f16.npy")
        let headURL = root.appendingPathComponent("head_f16.npy")
        let melURL = root.appendingPathComponent("mel_filters.npy")
        let tokenizerURL = root.appendingPathComponent("tokenizer.json")

        let embed = try DialogDCNNpyArray.load(contentsOf: embedURL)
        guard embed.dtype == .float16LE, embed.shape.count == 2 else {
            throw DialogDCNError.invalidCheckpoint("embed_f16.npy must be a 2D float16 matrix.")
        }
        self.embedTable = embed
        self.vocabSize = embed.shape[0]
        self.hiddenDim = embed.shape[1]

        let head = try DialogDCNNpyArray.load(contentsOf: headURL)
        guard head.shape.count == 2, head.shape[1] == hiddenDim else {
            throw DialogDCNError.invalidCheckpoint("head_f16.npy shape \(head.shape) does not match hiddenDim \(hiddenDim).")
        }
        self.headRows = head.shape[0]
        self.headWeights = head.toFloat32Array()

        let melFilters = try DialogDCNNpyArray.load(contentsOf: melURL)
        self.melFrontend = try DialogDCNMelSpectrogram(filters: melFilters.toFloat32Array())

        guard FileManager.default.fileExists(atPath: tokenizerURL.path) else {
            throw DialogDCNError.missingFile(tokenizerURL.path)
        }
        let tokenizerConfig = Config(["tokenizer_class": Config("Qwen2Tokenizer")])
        let tokenizerData = try HubApi.shared.configuration(fileURL: tokenizerURL)
        self.tokenizer = try AutoTokenizer.from(tokenizerConfig: tokenizerConfig, tokenizerData: tokenizerData)

        #if canImport(CoreML) && os(macOS) && arch(arm64)
        let audioURL = variantDir.appendingPathComponent("audio.mlmodelc", isDirectory: true)
        guard FileManager.default.fileExists(atPath: audioURL.path) else {
            throw DialogDCNError.missingFile(audioURL.path)
        }
        let audioConfig = MLModelConfiguration()
        audioConfig.computeUnits = .cpuAndNeuralEngine
        self.audioModel = try MLModel(contentsOf: audioURL, configuration: audioConfig)

        if #available(macOS 15.0, *) {
            for length in preloadLengths where meta.lengths.contains(length) {
                for chunk in 0..<meta.chunks {
                    _ = try loadLMChunk(chunk, length: length)
                }
            }
        }
        #else
        _ = preloadLengths
        throw DialogDCNError.unsupportedPlatform(
            "Dialog-DCN-1 Core ML runs on Apple Silicon macOS 15+ (Apple Neural Engine)."
        )
        #endif
    }

    /// Computes token counts and bucket selection without loading Core ML model graphs.
    public static func preflight(
        root: URL,
        variant: DialogDCNVariant,
        modelID: String,
        messages: [DialogDCNMessage],
        questions: [DialogDCNQuestion]
    ) throws -> DialogDCNPreflight {
        let variantDir = root.appendingPathComponent(variant.rawValue, isDirectory: true)
        let metaURL = variantDir.appendingPathComponent("meta.json")
        guard FileManager.default.fileExists(atPath: metaURL.path) else {
            throw DialogDCNError.missingFile(metaURL.path)
        }
        let meta = try JSONDecoder().decode(DialogDCNMetadata.self, from: Data(contentsOf: metaURL))
        let tokenizerURL = root.appendingPathComponent("tokenizer.json")
        guard FileManager.default.fileExists(atPath: tokenizerURL.path) else {
            throw DialogDCNError.missingFile(tokenizerURL.path)
        }
        let tokenizerConfig = Config(["tokenizer_class": Config("Qwen2Tokenizer")])
        let tokenizerData = try HubApi.shared.configuration(fileURL: tokenizerURL)
        let tokenizer = try AutoTokenizer.from(tokenizerConfig: tokenizerConfig, tokenizerData: tokenizerData)

        let clips = messages.compactMap(\.audio)
        guard !clips.isEmpty else {
            throw DialogDCNError.invalidInput("Dialog-DCN requires at least one user message with audio.")
        }
        let audioTokenCounts = clips.map { DialogDCNMelSpectrogram.totalAudioTokens(sampleCount: $0.count) }
        let parts = DialogDCNPrompt.renderConversation(messages).components(separatedBy: "<|audio_pad|>")
        var prefixTokens = 0
        for (idx, part) in parts.enumerated() {
            if !part.isEmpty {
                prefixTokens += tokenizer.encode(text: part, addSpecialTokens: false).count
            }
            if idx < audioTokenCounts.count {
                prefixTokens += audioTokenCounts[idx]
            }
        }
        let suffixLens = questions.map { q in
            tokenizer.encode(text: DialogDCNPrompt.renderQuestionSuffix(q), addSpecialTokens: false).count
        }
        let totalNeed = prefixTokens + suffixLens.reduce(0, +)
        let sorted = meta.lengths.sorted()
        let maxLen = sorted.last ?? 2048
        let batches: Int
        let chosenBucket: Int
        if totalNeed <= maxLen {
            batches = 1
            chosenBucket = sorted.first(where: { $0 >= totalNeed }) ?? maxLen
        } else {
            let maxSuffix = suffixLens.max() ?? 0
            if prefixTokens + maxSuffix > maxLen {
                throw DialogDCNError.promptTooLong(tokens: prefixTokens + maxSuffix, maximum: maxLen)
            }
            let budgetPerBatch = max(1, maxLen - prefixTokens)
            batches = max(2, Int(ceil(Double(suffixLens.reduce(0, +)) / Double(budgetPerBatch))))
            chosenBucket = maxLen
        }

        return DialogDCNPreflight(
            model: modelID,
            variant: variant.rawValue,
            audioClipCount: clips.count,
            totalAudioTokens: audioTokenCounts.reduce(0, +),
            promptTokens: totalNeed,
            bucketLength: chosenBucket,
            batchesRequired: batches,
            availableBuckets: sorted
        )
    }

    /// Evaluates one or more multiple-choice questions over the last user audio turn in `messages`.
    public func ask(
        messages: [DialogDCNMessage],
        questions: [DialogDCNQuestion],
        modelID: String = "speech-dialog-dcn-1-7b-coreml"
    ) throws -> DialogDCNResponse {
        #if canImport(CoreML) && os(macOS) && arch(arm64)
        guard #available(macOS 15.0, *) else {
            throw DialogDCNError.unsupportedPlatform("Dialog-DCN-1 multi-function Core ML requires macOS 15 or later.")
        }
        guard !questions.isEmpty else {
            throw DialogDCNError.invalidInput("Provide at least one Dialog-DCN question.")
        }
        let clips = messages.compactMap(\.audio)
        guard !clips.isEmpty else {
            throw DialogDCNError.invalidInput("The conversation requires at least one user message with audio.")
        }

        let started = ContinuousClock.now
        let audioEmbeddings = try clips.map { try embedAudio($0) }
        let (prefixIDs, slots) = buildPrefix(messages: messages, audioEmbeddings: audioEmbeddings)
        let suffixes = questions.map { suffixTokenIDs(for: $0) }
        let (answers, lastBucket) = try evaluateGroups(
            prefixIDs: prefixIDs,
            slots: slots,
            questions: questions,
            suffixes: suffixes
        )
        let elapsed = started.duration(to: .now)
        let ms = Double(elapsed.components.seconds) * 1_000.0 + Double(elapsed.components.attoseconds) / 1e15

        return DialogDCNResponse(
            model: modelID,
            variant: variant.rawValue,
            promptTokens: prefixIDs.count + suffixes.reduce(0) { $0 + $1.count },
            bucketLength: lastBucket,
            latencyMs: (ms * 10.0).rounded() / 10.0,
            answers: answers
        )
        #else
        throw DialogDCNError.unsupportedPlatform("Dialog-DCN-1 Core ML requires Apple Silicon macOS 15+.")
        #endif
    }

    /// Convenience helper for Voice Router: evaluates turn completion, addressee, and tone
    /// in a single shared-prefix ANE forward pass.
    public func analyzeVoiceTurn(
        messages: [DialogDCNMessage],
        modelID: String = "speech-dialog-dcn-1-7b-coreml"
    ) throws -> DialogDCNVoiceTurnAnalysis {
        let questions = try DialogDCNVoiceTurnAnalysis.standardQuestions()
        let response = try ask(messages: messages, questions: questions, modelID: modelID)
        let turnAnswer = response.answers[0]
        let addresseeAnswer = response.answers[1]
        let toneAnswer = response.answers[2]

        let finishedProb = turnAnswer.options.first?.probability ?? 0
        let stillSpeakingProb = turnAnswer.options.count > 1 ? turnAnswer.options[1].probability : 0
        let someoneElseProb = addresseeAnswer.options.count > 1 ? addresseeAnswer.options[1].probability : 0

        let status: String
        if turnAnswer.topOption.localizedCaseInsensitiveContains("finished") {
            status = "finished"
        } else if turnAnswer.topOption.localizedCaseInsensitiveContains("still speaking") {
            status = "still_speaking"
        } else {
            status = "no_response_needed"
        }

        let addressee: String
        if addresseeAnswer.topOption.localizedCaseInsensitiveContains("Someone else") {
            addressee = "bystander"
        } else if addresseeAnswer.topOption.localizedCaseInsensitiveContains("Themselves") {
            addressee = "self"
        } else {
            addressee = "agent"
        }

        return DialogDCNVoiceTurnAnalysis(
            endOfTurnStatus: status,
            endOfTurnProbability: turnAnswer.topProbability,
            shouldRespond: status == "finished" && finishedProb >= 0.45 && someoneElseProb < 0.70,
            stillSpeakingProbability: stillSpeakingProb,
            addressee: addressee,
            talkingToSomeoneElseProbability: someoneElseProb,
            tone: toneAnswer.topOption,
            toneProbability: toneAnswer.topProbability,
            latencyMs: response.latencyMs
        )
    }

    // MARK: - Private Core ML Execution

    #if canImport(CoreML) && os(macOS) && arch(arm64)
    private struct AudioEmbedSlot {
        let startIndex: Int
        let tokenCount: Int
        let data: [UInt16] // `[tokenCount, hiddenDim]` Float16 bits
    }

    private func buildPrefix(
        messages: [DialogDCNMessage],
        audioEmbeddings: [(tokenCount: Int, data: [UInt16])]
    ) -> ([Int], [AudioEmbedSlot]) {
        let parts = DialogDCNPrompt.renderConversation(messages).components(separatedBy: "<|audio_pad|>")
        var ids: [Int] = []
        var slots: [AudioEmbedSlot] = []
        for (idx, part) in parts.enumerated() {
            if !part.isEmpty {
                ids.append(contentsOf: tokenizer.encode(text: part, addSpecialTokens: false))
            }
            if idx < audioEmbeddings.count {
                let emb = audioEmbeddings[idx]
                slots.append(AudioEmbedSlot(startIndex: ids.count, tokenCount: emb.tokenCount, data: emb.data))
                ids.append(contentsOf: repeatElement(metadata.audioTokenID, count: emb.tokenCount))
            }
        }
        return (ids, slots)
    }

    private func suffixTokenIDs(for question: DialogDCNQuestion) -> [Int] {
        let key = question.text + "\u{0000}" + question.options.joined(separator: "\u{0000}")
        if let cached = suffixCache[key] { return cached }
        let rendered = DialogDCNPrompt.renderQuestionSuffix(question)
        let ids = tokenizer.encode(text: rendered, addSpecialTokens: false)
        suffixCache[key] = ids
        return ids
    }

    @available(macOS 15.0, *)
    private func loadLMChunk(_ index: Int, length: Int) throws -> MLModel {
        let key = "\(index)-\(length)"
        if let cached = lmCache[key] { return cached }
        let url = variantURL.appendingPathComponent("lm\(index).mlmodelc", isDirectory: true)
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw DialogDCNError.missingFile(url.path)
        }
        let config = MLModelConfiguration()
        config.computeUnits = .cpuAndNeuralEngine
        config.functionName = "len\(length)"
        let model = try MLModel(contentsOf: url, configuration: config)
        lmCache[key] = model
        return model
    }

    private func embedAudio(_ audio: [Float]) throws -> (tokenCount: Int, data: [UInt16]) {
        let (mel, frameCount) = melFrontend.extract(audio: audio)
        var allTokens = 0
        var allBits: [UInt16] = []

        var windowStart = 0
        while windowStart < frameCount {
            let partFrames = min(DialogDCNMelSpectrogram.windowFrames, frameCount - windowStart)
            let tokenCount = DialogDCNMelSpectrogram.audioTokenCount(frames: partFrames)

            let melArray = try MLMultiArray(
                shape: [1, NSNumber(value: DialogDCNMelSpectrogram.melBins), NSNumber(value: DialogDCNMelSpectrogram.windowFrames)],
                dataType: .float16
            )
            let melPtr = melArray.dataPointer.assumingMemoryBound(to: UInt16.self)
            let melStride1 = melArray.strides[1].intValue
            let melStride2 = melArray.strides[2].intValue
            memset(melPtr, 0, melArray.count * 2)
            for m in 0..<DialogDCNMelSpectrogram.melBins {
                let srcRow = m * frameCount + windowStart
                let dstRow = m * melStride1
                for f in 0..<partFrames {
                    melPtr[dstRow + f * melStride2] = DialogDCNNpyArray.float32ToFloat16Bits(mel[srcRow + f])
                }
            }

            let validArray = try MLMultiArray(
                shape: [1, NSNumber(value: DialogDCNMelSpectrogram.windowTokens)],
                dataType: .float16
            )
            let validPtr = validArray.dataPointer.assumingMemoryBound(to: UInt16.self)
            let oneBits = DialogDCNNpyArray.float32ToFloat16Bits(1.0)
            let zeroBits = DialogDCNNpyArray.float32ToFloat16Bits(0.0)
            let validStride = validArray.strides[1].intValue
            for i in 0..<DialogDCNMelSpectrogram.windowTokens {
                validPtr[i * validStride] = i < tokenCount ? oneBits : zeroBits
            }

            let provider = try MLDictionaryFeatureProvider(dictionary: [
                "mel": MLFeatureValue(multiArray: melArray),
                "valid": MLFeatureValue(multiArray: validArray),
            ])
            let output = try audioModel.prediction(from: provider)
            guard let embeds = output.featureValue(for: "embeds")?.multiArrayValue else {
                throw DialogDCNError.inferenceFailed("audio.mlmodelc did not return 'embeds'.")
            }

            let outPtr = embeds.dataPointer.assumingMemoryBound(to: UInt16.self)
            let shapeCount = embeds.shape.count
            let tokenStride = shapeCount == 3 ? embeds.strides[1].intValue : embeds.strides[0].intValue
            let dimStride = shapeCount == 3 ? embeds.strides[2].intValue : embeds.strides[1].intValue
            allBits.reserveCapacity(allBits.count + tokenCount * hiddenDim)
            for t in 0..<tokenCount {
                let rowBase = t * tokenStride
                if dimStride == 1 {
                    let slice = UnsafeBufferPointer(start: outPtr.advanced(by: rowBase), count: hiddenDim)
                    allBits.append(contentsOf: slice)
                } else {
                    for d in 0..<hiddenDim {
                        allBits.append(outPtr[rowBase + d * dimStride])
                    }
                }
            }

            allTokens += tokenCount
            windowStart += DialogDCNMelSpectrogram.windowFrames
        }

        return (allTokens, allBits)
    }

    @available(macOS 15.0, *)
    private func evaluateGroups(
        prefixIDs: [Int],
        slots: [AudioEmbedSlot],
        questions: [DialogDCNQuestion],
        suffixes: [[Int]]
    ) throws -> ([DialogDCNAnswer], Int) {
        if let batch = try DialogDCNPrompt.pack(
            prefixIDs: prefixIDs,
            questionSuffixes: suffixes,
            availableLengths: metadata.lengths
        ) {
            let answers = try runPackedBatch(batch: batch, slots: slots, questions: questions)
            return (answers, batch.bucketLength)
        }
        let mid = questions.count / 2
        let left = try evaluateGroups(
            prefixIDs: prefixIDs,
            slots: slots,
            questions: Array(questions[..<mid]),
            suffixes: Array(suffixes[..<mid])
        )
        let right = try evaluateGroups(
            prefixIDs: prefixIDs,
            slots: slots,
            questions: Array(questions[mid...]),
            suffixes: Array(suffixes[mid...])
        )
        return (left.0 + right.0, max(left.1, right.1))
    }

    @available(macOS 15.0, *)
    private func runPackedBatch(
        batch: DialogDCNPrompt.PackedBatch,
        slots: [AudioEmbedSlot],
        questions: [DialogDCNQuestion]
    ) throws -> [DialogDCNAnswer] {
        let T = batch.bucketLength
        let headDim = metadata.headDim

        // 1. Hidden input `[1, T, hiddenDim]` Float16
        let hiddenArray = try MLMultiArray(
            shape: [1, NSNumber(value: T), NSNumber(value: hiddenDim)],
            dataType: .float16
        )
        let hPtr = hiddenArray.dataPointer.assumingMemoryBound(to: UInt16.self)
        let hStride1 = hiddenArray.strides[1].intValue
        let hStride2 = hiddenArray.strides[2].intValue
        memset(hPtr, 0, hiddenArray.count * 2)

        var rowScratch = [UInt16](repeating: 0, count: hiddenDim)
        for (posIdx, tokenID) in batch.tokenIDs.enumerated() {
            try rowScratch.withUnsafeMutableBufferPointer { buf in
                try embedTable.copyFloat16Row(tokenID, into: buf.baseAddress!)
            }
            let dstBase = posIdx * hStride1
            if hStride2 == 1 {
                rowScratch.withUnsafeBufferPointer { src in
                    _ = memcpy(hPtr.advanced(by: dstBase), src.baseAddress!, hiddenDim * 2)
                }
            } else {
                for d in 0..<hiddenDim {
                    hPtr[dstBase + d * hStride2] = rowScratch[d]
                }
            }
        }
        for slot in slots {
            for t in 0..<slot.tokenCount {
                let dstBase = (slot.startIndex + t) * hStride1
                let srcOffset = t * hiddenDim
                if hStride2 == 1 {
                    slot.data.withUnsafeBufferPointer { src in
                        _ = memcpy(hPtr.advanced(by: dstBase), src.baseAddress!.advanced(by: srcOffset), hiddenDim * 2)
                    }
                } else {
                    for d in 0..<hiddenDim {
                        hPtr[dstBase + d * hStride2] = slot.data[srcOffset + d]
                    }
                }
            }
        }

        // 2. Mask `[1, 1, T, T]` Float16
        let maskBits = DialogDCNPrompt.buildAttentionMask(batch: batch)
        let maskArray = try MLMultiArray(
            shape: [1, 1, NSNumber(value: T), NSNumber(value: T)],
            dataType: .float16
        )
        copy2DFloat16(maskBits, rows: T, cols: T, into: maskArray, rowAxis: 2, colAxis: 3)

        // 3. RoPE cos / sin `[1, 1, T, headDim]` Float16
        let (cosBits, sinBits) = DialogDCNPrompt.buildRoPE(
            batch: batch,
            headDim: headDim,
            ropeTheta: metadata.ropeTheta
        )
        let cosArray = try MLMultiArray(
            shape: [1, 1, NSNumber(value: T), NSNumber(value: headDim)],
            dataType: .float16
        )
        let sinArray = try MLMultiArray(
            shape: [1, 1, NSNumber(value: T), NSNumber(value: headDim)],
            dataType: .float16
        )
        copy2DFloat16(cosBits, rows: T, cols: headDim, into: cosArray, rowAxis: 2, colAxis: 3)
        copy2DFloat16(sinBits, rows: T, cols: headDim, into: sinArray, rowAxis: 2, colAxis: 3)

        // 4. Chain `lm0..lm{chunks-1}` on ANE
        var currentHidden = hiddenArray
        for chunkIdx in 0..<metadata.chunks {
            let chunkModel = try loadLMChunk(chunkIdx, length: T)
            let provider = try MLDictionaryFeatureProvider(dictionary: [
                "hidden": MLFeatureValue(multiArray: currentHidden),
                "cos": MLFeatureValue(multiArray: cosArray),
                "sin": MLFeatureValue(multiArray: sinArray),
                "mask": MLFeatureValue(multiArray: maskArray),
            ])
            let output = try chunkModel.prediction(from: provider)
            guard let nextHidden = output.featureValue(for: "out")?.multiArrayValue else {
                throw DialogDCNError.inferenceFailed("lm\(chunkIdx).mlmodelc did not return 'out'.")
            }
            currentHidden = nextHidden
        }

        // 5. Project answer-token hidden states through `head_f16` and softmax per question
        let finalPtr = currentHidden.dataPointer.assumingMemoryBound(to: UInt16.self)
        let fShapeCount = currentHidden.shape.count
        let fTokenStride = fShapeCount == 3 ? currentHidden.strides[1].intValue : currentHidden.strides[0].intValue
        let fDimStride = fShapeCount == 3 ? currentHidden.strides[2].intValue : currentHidden.strides[1].intValue

        var hiddenF32 = [Float](repeating: 0, count: hiddenDim)
        var answers: [DialogDCNAnswer] = []
        answers.reserveCapacity(questions.count)

        for (qIdx, question) in questions.enumerated() {
            let endPos = batch.answerPositions[qIdx]
            let rowBase = endPos * fTokenStride
            for d in 0..<hiddenDim {
                hiddenF32[d] = DialogDCNNpyArray.float16BitsToFloat32(finalPtr[rowBase + d * fDimStride])
            }
            let optCount = min(question.options.count, headRows)
            var logits = [Float](repeating: 0, count: optCount)
            for optIdx in 0..<optCount {
                let wBase = optIdx * hiddenDim
                var dot: Float = 0
                for d in 0..<hiddenDim {
                    dot += hiddenF32[d] * headWeights[wBase + d]
                }
                logits[optIdx] = dot
            }
            let probs = DialogDCNPrompt.softmax(logits)
            let scores = zip(question.options, probs).map { DialogDCNAnswer.OptionScore(option: $0, probability: $1) }
            answers.append(DialogDCNAnswer(id: question.id, question: question.text, options: scores))
        }
        return answers
    }

    private func copy2DFloat16(
        _ source: [UInt16],
        rows: Int,
        cols: Int,
        into array: MLMultiArray,
        rowAxis: Int,
        colAxis: Int
    ) {
        let ptr = array.dataPointer.assumingMemoryBound(to: UInt16.self)
        let rowStride = array.strides[rowAxis].intValue
        let colStride = array.strides[colAxis].intValue
        if colStride == 1 && rowStride == cols {
            source.withUnsafeBufferPointer { buf in
                _ = memcpy(ptr, buf.baseAddress!, rows * cols * 2)
            }
        } else {
            for r in 0..<rows {
                let dstRow = r * rowStride
                let srcRow = r * cols
                for c in 0..<cols {
                    ptr[dstRow + c * colStride] = source[srcRow + c]
                }
            }
        }
    }
    #endif
}
