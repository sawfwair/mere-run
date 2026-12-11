import Foundation
import MereRunCore
import MLX
import MLXRandom
@preconcurrency import Tokenizers

struct ACEMusicLanguageModel {
    private struct LoopConfiguration: Decodable {
        let layout: [Int]
        let depth: Int
        let injection: String
        let orthoEps: Float
    }

    private static let context = 24576
    private let model: Q35ACEMusicLoop
    private let tokenizer: any Tokenizer
    private let firstMusicID: Int
    private let lastMusicID: Int
    private let endIDs: Set<Int>
    private let planEnd: Int
    private let draftDirectory: URL

    init(directory: URL, tokenizer: any Tokenizer) throws {
        let config = try JSONDecoder().decode(
            Q35Config.self, from: Data(contentsOf: directory.appendingPathComponent("config.json"))
        )
        let loop = directory.appendingPathComponent("loop")
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let loopConfig = try decoder.decode(
            LoopConfiguration.self, from: Data(contentsOf: loop.appendingPathComponent("config.json"))
        )
        guard loopConfig.layout == [8, 8, 8], loopConfig.injection == "orthoinj",
              loopConfig.orthoEps.isFinite, loopConfig.orthoEps > 0 else {
            throw ACEMusicError.invalidCheckpoint("Unsupported Flash LM loop configuration.")
        }
        let width = config.textConfig.hiddenSize
        guard width == 2048 else { throw ACEMusicError.invalidCheckpoint("Flash LM requires a width of 2048.") }
        var parameters = ACEMusicWeights(arrays: try loadArrays(url: loop.appendingPathComponent("weights.safetensors")))
        let projection = try parameters.take("projection.weight", [width, width], dtype: .bfloat16)
        let logA = try parameters.take("log_a", [width], dtype: .bfloat16)
        let bias = try parameters.take("dt_bias", [width], dtype: .bfloat16)
        try parameters.finish()
        let state = MLXRandom.normal([Self.context, width], dtype: .bfloat16, key: MLXRandom.key(42)) / sqrt(Float(width))
        let text = try Self.nativeWeights(from: loadArrays(url: directory.appendingPathComponent("model.safetensors")))
        guard let first = tokenizer.convertTokenToId("<|00000|>"), let last = tokenizer.convertTokenToId("<|32767|>"),
              first >= 0, last < config.textConfig.vocabSize, last - first == 32767,
              let planEnd = tokenizer.convertTokenToId("</think>"),
              tokenizer.encode(text: "</think>", addSpecialTokens: false) == [planEnd],
              let end = tokenizer.convertTokenToId("<|im_end|>") else {
            throw ACEMusicError.invalidCheckpoint("The tokenizer does not match the Flash language model.")
        }
        self.model = try Q35ACEMusicLoop(
            config: config, weights: text, projection: projection, logA: logA, stepBias: bias,
            initialState: state, orthoEpsilon: loopConfig.orthoEps, depth: loopConfig.depth
        )
        self.tokenizer = tokenizer
        self.firstMusicID = first
        self.lastMusicID = last
        self.endIDs = Set(config.eosTokenIds + [end] + [tokenizer.eosTokenId].compactMap { $0 })
        self.planEnd = planEnd
        self.draftDirectory = directory.deletingLastPathComponent().appendingPathComponent("drafter")
    }

    static func nativeWeights(from checkpoint: [String: MLXArray]) throws -> [String: MLXArray] {
        var weights = ACEMusicWeights(arrays: checkpoint)
        let text = Dictionary(uniqueKeysWithValues: weights.extract("model.language_model.").map { name, tensor in
            ("model." + name, tensor)
        })
        try weights.finish()
        return text
    }

    struct Prepared {
        let plan: ACEMusicPlan
        let score: String?
        let prompt: String
    }

    func prepare(
        _ request: ACEMusicRequest, session: ACEMusicSession? = nil, control: ACEMusicControl,
        onDraft: (Int, Int) -> Void = { _, _ in }
    ) throws -> Prepared {
        let plan: ACEMusicPlan
        if let saved = session?.state.plan, let restored = ACEMusicPlan(generated: saved, request: request) {
            plan = restored
        } else {
            plan = try makePlan(request, session: session, control: control, onDraft: onDraft)
            session?.state.plan = plan.text
            session?.state.textCursor = nil
            try session?.commit()
        }
        var score = session?.score ?? request.options.score
        if score == nil, request.options.writeScore, session?.state.scoreAttempted != true,
           session?.state.codes.isEmpty != false {
            let prefix = request.chat + plan.text + "\n<abc>\n"
            let result = try sampleText(
                prefix, limit: 8192, sampling: request.options.scoreSampling, seed: request.seed,
                stage: .score, attempt: 0, session: session, control: control,
                drafts: request.options.draftTextTokens, onDraft: onDraft
            )
            score = ACEMusicScore.completedPrefix(result.components(separatedBy: "</abc>")[0])
        }
        session?.state.score = score
        session?.state.scoreAttempted = true
        session?.state.textCursor = nil
        try session?.commit()
        let prefix = request.chat(usesScore: score != nil) + plan.text
        let prompt = score.map { prefix + "\n<abc>\n" + $0 + "\n</abc>\n\n" } ?? prefix + "\n\n"
        return Prepared(plan: plan, score: score, prompt: prompt)
    }

    private func makePlan(
        _ request: ACEMusicRequest, session: ACEMusicSession?, control: ACEMusicControl, onDraft: (Int, Int) -> Void
    ) throws -> ACEMusicPlan {
        let unfinished = session?.state.textCursor
        let start = unfinished?.stage == .plan ? unfinished?.attempt ?? 0 : 0
        for attempt in start..<5 {
            let text = try sampleText(
                request.chat, limit: 1024, sampling: request.options.planSampling, seed: request.seed &+ UInt64(attempt * 1_000_003),
                stage: .plan, attempt: attempt, session: session, control: control,
                drafts: request.options.draftTextTokens, onDraft: onDraft
            )
            if let plan = ACEMusicPlan(generated: text, request: request) { return plan }
        }
        throw ACEMusicError.generationFailed("The language model did not return a complete song plan.")
    }

    private func sampleText(
        _ prompt: String, limit: Int, sampling: ACEMusicSampling, seed: UInt64,
        stage: ACEMusicSession.TextCursor.Stage, attempt: Int, session: ACEMusicSession?, control: ACEMusicControl,
        drafts: Int, onDraft: (Int, Int) -> Void
    ) throws -> String {
        let prefix = tokenizer.encode(text: prompt, addSpecialTokens: false)
        let score = stage == .score
        let vocabularySize = score ? tokenizer.convertTokenToId("<|endoftext|>") ?? firstMusicID : firstMusicID
        let existing = session?.state.textCursor
        var cursor = if let existing, existing.stage == stage, existing.attempt == attempt { existing }
            else { ACEMusicSession.TextCursor(stage: stage, attempt: attempt) }
        session?.state.textCursor = cursor
        let maximum = min(limit, Self.context - prefix.count)
        guard !prefix.isEmpty, maximum > 0, cursor.tokens.count <= maximum else {
            throw ACEMusicError.invalidRequest("The text prompt and saved prefix exceed the language model context.")
        }
        func ended() -> Bool {
            if !score { return cursor.tokens.last == planEnd }
            return tokenizer.decode(tokens: Array(cursor.tokens.suffix(10)), skipSpecialTokens: false).contains("</abc>")
        }
        func save(_ token: Int, key: MLXArray) throws {
            cursor.tokens.append(token)
            if let session {
                cursor.randomKey = key.asArray(UInt32.self)
                session.state.textCursor = cursor
                if cursor.tokens.count.isMultiple(of: 32) { try session.commit() }
            }
        }
        let initialKey = cursor.randomKey.map { MLXArray($0) } ?? MLXRandom.key(seed)
        if drafts > 0 {
            if !ended() {
                let search = DraftSearch(vocabulary: Array(0..<vocabularySize), limit: maximum, proposals: drafts, settings: sampling)
                try sampleDrafted(prefix, retained: cursor.tokens, search: search, initialKey: initialKey,
                                  control: control, onDraft: onDraft) { token, key in
                    try save(token, key: key)
                    return ended()
                }
            }
            return tokenizer.decode(tokens: cursor.tokens, skipSpecialTokens: false)
        }
        let cache = model.makeCache()
        let blocked = arange(lastMusicID + 1) .>= vocabularySize
        var input = prefix + cursor.tokens
        var position = 0
        var rng = initialKey
        for _ in cursor.tokens.count..<maximum {
            try control.check()
            if ended() { break }
            let logits = forward(input, position: position, cache: cache)
            position += input.count
            let scores = penalized(MLX.where(blocked, MLXArray(-Float.infinity), logits), history: cursor.tokens, settings: sampling)
            let (next, draw) = MLXRandom.split(key: rng)
            rng = next
            let id = Self.draw(scores, settings: sampling, key: draw)
            model.evaluate(cache: cache)
            if endIDs.contains(id) { break }
            try save(id, key: rng)
            if cursor.tokens.count.isMultiple(of: 64), Memory.cacheMemory > 1_073_741_824 { Memory.clearCache() }
            input = [id]
        }
        return tokenizer.decode(tokens: cursor.tokens, skipSpecialTokens: false)
    }

    func writeMusic(
        _ prepared: Prepared, codes retained: [Int], randomKey: [UInt32]?, control: ACEMusicControl,
        onDraft: (Int, Int) -> Void = { _, _ in },
        onToken: (Int, [UInt32]) throws -> Void
    ) throws {
        let request = prepared.plan.request
        let settings = request.options.musicSampling
        let prefix = tokenizer.encode(text: prepared.prompt, addSpecialTokens: false)
        let limit = min(Int((request.duration ?? 600) * 25), Self.context - prefix.count)
        guard !prefix.isEmpty, retained.count <= limit, limit > 0 else {
            throw ACEMusicError.invalidRequest("The song plan and saved music fill the language model context.")
        }
        if request.options.draftTokens > 0 {
            let vocabulary = Array(Set(firstMusicID...lastMusicID).union(endIDs)).sorted()
            let search = DraftSearch(vocabulary: vocabulary, limit: limit, proposals: request.options.draftTokens, settings: settings)
            let initialKey = randomKey.map { MLXArray($0) } ?? MLXRandom.key(request.seed &+ 1)
            var emitted = !retained.isEmpty
            try sampleDrafted(prefix, retained: retained.map { $0 + firstMusicID }, search: search, initialKey: initialKey,
                              control: control, onDraft: onDraft) { token, key in
                try onToken(token - firstMusicID, key.asArray(UInt32.self))
                emitted = true
                return false
            }
            guard emitted else { throw ACEMusicError.generationFailed("The language model finished without generating music tokens.") }
            return
        }
        let cache = model.makeCache()
        let start = prefix + retained.map { $0 + firstMusicID }
        var ids = retained.map { $0 + firstMusicID }
        var input = start
        var position = 0
        var rng = randomKey.map { MLXArray($0) } ?? MLXRandom.key(request.seed &+ 1)
        let vocabulary = arange(lastMusicID + 1)
        var allowed = (vocabulary .>= firstMusicID) .&& (vocabulary .<= lastMusicID)
        for stop in endIDs { allowed = allowed .|| (vocabulary .== stop) }
        for _ in retained.count..<limit {
            try control.check()
            let logits = forward(input, position: position, cache: cache)
            position += input.count
            let scores = penalized(MLX.where(allowed, logits, MLXArray(-Float.infinity)), history: ids, settings: settings)
            let (next, draw) = MLXRandom.split(key: rng)
            rng = next
            let id = Self.draw(scores, settings: settings, key: draw)
            model.evaluate(cache: cache)
            if endIDs.contains(id) { break }
            ids.append(id)
            try onToken(id - firstMusicID, rng.asArray(UInt32.self))
            if ids.count.isMultiple(of: 64), Memory.cacheMemory > 1_073_741_824 { Memory.clearCache() }
            input = [id]
        }
        guard !ids.isEmpty else {
            throw ACEMusicError.generationFailed("The language model finished without generating music tokens.")
        }
    }

    private struct DraftSearch {
        let vocabulary: [Int]
        let limit: Int
        let proposals: Int
        let settings: ACEMusicSampling
    }

    private func sampleDrafted(
        _ prefix: [Int], retained: [Int], search: DraftSearch, initialKey: MLXArray, control: ACEMusicControl,
        onDraft: (Int, Int) -> Void, onToken: (Int, MLXArray) throws -> Bool
    ) throws {
        let limit = search.limit
        guard retained.count < limit else { return }
        try control.check()
        let vocabulary = search.vocabulary
        let indices = MLXArray(vocabulary)
        let project = model.compactProjection(vocabulary: indices)
        let positions = Dictionary(uniqueKeysWithValues: vocabulary.enumerated().map { ($1, $0) })
        let draft = try ACEMusicDrafter(directory: draftDirectory, depth: model.depth, vocabulary: indices)
        let taps = Set(draft.taps)
        let settings = search.settings
        var targetCache = model.makeCache()
        var history = retained
        let prompt = prefix + history
        var position = prompt.count
        var rng = initialKey
        var proposedCount = 0
        var acceptedCount = 0
        defer { onDraft(acceptedCount, proposedCount) }
        func random() -> MLXArray {
            let (next, draw) = MLXRandom.split(key: rng)
            rng = next
            return draw
        }
        func distribution(_ logits: MLXArray, _ history: [Int]) -> MLXArray {
            let recent = history.suffix(settings.repetitionWindow).compactMap { positions[$0] }
            return Self.distribution(
                applyRepetitionPenalty(logits: logits.asType(.float32), tokens: Array(Set(recent)).sorted(),
                                       penalty: settings.repetitionPenalty),
                settings: settings
            )
        }
        let prefill = model.forward(MLXArray(prompt).reshaped(1, prompt.count), at: 0, cache: targetCache,
                                    taps: taps, retainAll: false)
        draft.append(features: prefill.features)
        let first = distribution(project(prefill.hidden).flattened(), history)
        var anchor = vocabulary[Self.draw(first, key: random())]
        model.evaluate(cache: targetCache)
        while !endIDs.contains(anchor), history.count < limit {
            try control.check()
            history.append(anchor)
            if try onToken(anchor, rng) { return }
            let count = min(search.proposals, draft.blockSize, limit - history.count)
            guard count > 0 else { break }
            let base = draft.predictions(anchor: anchor, count: count)
            var proposals: [Int] = []
            var probabilities: [MLXArray] = []
            var previous = anchor
            for row in 0..<count {
                let q = distribution(base[row] + draft.bias(previous: previous), history + proposals)
                previous = vocabulary[Self.draw(q, key: random())]
                proposals.append(previous)
                probabilities.append(q)
                if endIDs.contains(previous) { break }
            }

            proposedCount += proposals.count
            let candidate = targetCache.map { $0.fork() }
            let block = [anchor] + proposals
            let verification = model.forward(MLXArray(block).reshaped(1, block.count), at: position, cache: candidate,
                                              taps: taps, retainAll: true, verifying: true)
            let logits = project(verification.hidden)[0]
            var accepted = 0
            var correction: Int?
            for (row, proposal) in proposals.enumerated() {
                let p = distribution(logits[row], history)
                let q = probabilities[row]
                guard let index = positions[proposal] else { preconditionFailure("The draft must sample from its own vocabulary.") }
                let threshold = min(1, (p[index] / q[index]).item(Float.self))
                let draw = MLXRandom.uniform(key: random()).item(Float.self)
                if draw >= threshold {
                    let residual = maximum(p - q, 0)
                    correction = vocabulary[Self.draw(residual, key: random())]
                    break
                }
                accepted += 1
                acceptedCount += 1
                if endIDs.contains(proposal) { return }
                history.append(proposal)
                if try onToken(proposal, rng) { return }
            }
            guard history.count < limit else { break }
            if let correction {
                let kept = accepted + 1
                if candidate.allSatisfy({ $0.canRestoreVerificationPrefix(totalTokens: block.count, tokenCount: kept) }) {
                    for entry in candidate { _ = entry.restoreVerificationPrefix(totalTokens: block.count, tokenCount: kept) }
                    targetCache = candidate
                    draft.append(features: verification.features.mapValues { $0[0..., 0..<kept, 0...] })
                } else {
                    let confirmed = MLXArray(Array(block.prefix(kept))).reshaped(1, kept)
                    let replay = model.forward(confirmed, at: position, cache: targetCache, taps: taps, retainAll: false)
                    draft.append(features: replay.features)
                }
                position += kept
                anchor = correction
            } else {
                targetCache = candidate
                for entry in targetCache { entry.commitVerification() }
                draft.append(features: verification.features)
                position += block.count
                anchor = vocabulary[Self.draw(distribution(logits[accepted], history), key: random())]
            }
            model.evaluate(cache: targetCache)
            if Memory.cacheMemory > 1_073_741_824 { Memory.clearCache() }
        }
    }

    private func forward(_ input: [Int], position: Int, cache: [Q35LayerCache]) -> MLXArray {
        let hidden = model.hidden(MLXArray(input).reshaped(1, input.count), at: position, cache: cache)
        return model.output(hidden).asType(.float32)
    }

    private func penalized(_ logits: MLXArray, history: [Int], settings: ACEMusicSampling) -> MLXArray {
        applyRepetitionPenalty(logits: logits, tokens: Array(Set(history.suffix(settings.repetitionWindow))).sorted(),
                               penalty: settings.repetitionPenalty)
    }

    private static func draw(_ logits: MLXArray, settings: ACEMusicSampling, key: MLXArray) -> Int {
        let (candidates, values) = nucleus(logits, settings: settings)
        return candidates[MLXRandom.categorical(values, key: key)].item(Int.self)
    }

    private static func nucleus(_ logits: MLXArray, settings: ACEMusicSampling) -> (MLXArray, MLXArray) {
        let top = argPartition(-logits, kth: settings.topK - 1)[0..<settings.topK]
        let order = argSort(-logits[top])
        let candidates = top[order]
        let values = logits[candidates] / settings.temperature
        let probabilities = softmax(values, axis: -1)
        let excluded = (cumsum(probabilities, axis: -1) - probabilities) .>= settings.topP
        return (candidates, MLX.where(excluded, MLXArray(-Float.infinity), values))
    }

    private static func distribution(_ logits: MLXArray, settings: ACEMusicSampling) -> MLXArray {
        let (candidates, values) = nucleus(logits, settings: settings)
        return MLXArray.zeros(like: logits).at[candidates].add(softmax(values, axis: -1))
    }

    private static func draw(_ probabilities: MLXArray, key: MLXArray) -> Int {
        MLXRandom.categorical(log(probabilities), key: key).item(Int.self)
    }
}
