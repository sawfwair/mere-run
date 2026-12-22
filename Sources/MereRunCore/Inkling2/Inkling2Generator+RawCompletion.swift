import Foundation
import MLX
import MereRunInkling2Model
@preconcurrency import Tokenizers

/// The prompt state that sibling continuations share.
struct Inkling2RawCompletionContext {
    let model: Inkling2Model
    let tokenizer: any Tokenizer
    /// The cache after the prompt, holding one row.
    let cache: Inkling2Cache
    /// Logits for the first generated token, shaped `[1, 1, vocabulary]`.
    let initial: MLXArray
    /// Earlier loop passes' logits for the first generated token, when the prompt's last forward probed them.
    let initialPasses: [MLXArray]
    let sampling: GenerationConfig
    let eos: Set<Int>
    /// Tokens each continuation may generate before its stop mode decides.
    let budget: Int
    /// Tokens the context leaves for output, which bounds the natural stop mode's grace window.
    let available: Int
    let promptTokens: [Int]
}

struct Inkling2RawCompletionResult {
    let choices: [RawCompletionChoice]
    let decodeSeconds: Double
    let firstTokenSeconds: Double?
    let logprobCaptureSeconds: Double
}

/// One continuation while it decodes.
private struct Inkling2Lane {
    let index: Int
    var tokens: [Int] = []
    /// Prompt and generated tokens, for penalties and policy measurements.
    var history: [Int]
    var repetition: MLXArray?
    var decoder = IncrementalTokenTextDecoder()
    var text = ""
    var records: [RawCompletionToken] = []
    var finish: (reason: ChatFinishReason, sequence: String?)?
}

extension Inkling2Generator {
    /// Tokens the natural stop mode may add past the budget to reach a sentence or paragraph end.
    static let naturalGraceTokens = 48

    /// Loop controls for one forward of a raw completion, or nil when it runs the trained loop unprobed.
    static func rawCompletionLoopOptions(_ options: RawCompletionOptions, probe: Inkling2LoopProbe?) -> Inkling2LoopOptions? {
        guard options.loopPasses != nil || probe != nil else { return nil }
        return Inkling2LoopOptions(passes: options.loopPasses, probe: probe)
    }

    /// Whether a raw completion needs the prompt's last token in a forward of its own: to probe
    /// earlier passes, or to run fewer passes without storing a short-looped prefix.
    static func rawCompletionNeedsSeparateLastToken(_ options: RawCompletionOptions?) -> Bool {
        guard let options else { return false }
        return options.loopPasses != nil || options.passTopLogprobs > 0
    }

    /// Decodes every continuation of one prompt together: each step samples one token per
    /// unfinished continuation and runs a single batched forward. Rows leave the batch as they finish.
    func decodeRawCompletion(
        _ request: ChatRequest, options: RawCompletionOptions, context: Inkling2RawCompletionContext,
        progressHandler: (@Sendable (ChatProgress) -> Void)?
    ) throws -> Inkling2RawCompletionResult {
        let start = Date()
        let tokenizer = context.tokenizer
        var sampling = context.sampling
        let capture = request.logprobCapture
        if capture.isEnabled || options.measuresTokens {
            // The measured policy must be the policy that selected the token.
            sampling.topPPrefilter = 0
        }
        let measuring = capture.isEnabled || options.measuresTokens
        let probing = options.passTopLogprobs > 0
        let count = options.choices
        let hardBudget = options.stopMode == .natural
            ? min(context.budget + Self.naturalGraceTokens, context.available) : context.budget
        let forkMinimum = max(4, context.budget / 4)

        let seedHistory = repetitionHistoryArray(promptTokens: context.promptTokens, config: sampling)
        var lanes = (0..<count).map { Inkling2Lane(index: $0, history: context.promptTokens, repetition: seedHistory) }
        var active = Array(0..<count)
        var cache = count > 1 ? context.cache.expanded(toBatch: count) : context.cache
        var logits = count > 1 ? repeated(context.initial, count: count, axis: 0) : context.initial
        var passLogits = context.initialPasses.map { count > 1 ? repeated($0, count: count, axis: 0) : $0 }
        var firstTokenSeconds: Double?
        var captureSeconds = 0.0

        while !active.isEmpty {
            try Task.checkCancellation()
            let rows = active.indices
            let sampled = rows.map { row in
                sampledTokenArray(logits: logits[row, -1, 0...], config: sampling,
                                  previousTokenIndices: lanes[active[row]].repetition, banMask: nil)
            }
            let tokenArray = stacked(sampled, axis: 0).asType(.int32).reshaped(active.count, 1)
            for row in rows {
                lanes[active[row]].repetition = appendingRepetitionHistory(
                    lanes[active[row]].repetition, token: sampled[row], config: sampling)
            }
            // Queue the next forward before reading this step back, so the GPU stays busy.
            let continues = active.contains { lanes[$0].tokens.count + 1 < hardBudget }
            let probe = probing && continues ? Inkling2LoopProbe() : nil
            var next: MLXArray?
            if continues {
                let embedded = try context.model.embeddings(tokenArray)
                let forward: MLXArray
                if let loop = Self.rawCompletionLoopOptions(options, probe: probe) {
                    forward = try context.model.forward(embeddings: embedded, cache: cache, loop: loop)
                } else {
                    forward = try context.model.forward(embeddings: embedded, cache: cache)
                }
                asyncEval([forward, tokenArray] + (probe?.passLogits ?? []))
                next = forward
            }
            let chosen = tokenArray.asArray(Int32.self).map(Int.init)
            if firstTokenSeconds == nil { firstTokenSeconds = Date().timeIntervalSince(start) }

            for row in rows {
                let laneIndex = active[row]
                let token = chosen[row]
                let rowLogits = logits[row, -1, 0...]
                var measurement: ChatTokenLogprob?
                if measuring {
                    let captureStart = Date()
                    measurement = tokenLogprobMeasurement(logits: rowLogits, selectedToken: token, config: sampling,
                                                          previousTokens: lanes[laneIndex].history,
                                                          topLogprobs: capture.topLogprobs)
                    captureSeconds += Date().timeIntervalSince(captureStart)
                }
                if options.stopMode == .fork, let measurement, lanes[laneIndex].tokens.count >= forkMinimum,
                   measurement.policyEntropy > options.forkEntropy {
                    // Stop before an uncertain choice, so the writer branches there.
                    lanes[laneIndex].finish = (.stop, nil)
                    continue
                }
                if context.eos.contains(token) {
                    lanes[laneIndex].finish = (.stop, nil)
                    continue
                }
                lanes[laneIndex].tokens.append(token)
                lanes[laneIndex].history.append(token)
                let decoded = tokenizer.decode(tokens: lanes[laneIndex].tokens)
                let piece = lanes[laneIndex].decoder.append(decodedText: decoded)
                lanes[laneIndex].text += piece
                var record = RawCompletionToken(choice: lanes[laneIndex].index, tokenID: token, text: piece)
                if capture.isEnabled, var measured = measurement {
                    measured.region = .visible
                    if capture.includesTokens {
                        measured.token = tokenizer.decode(tokens: [token])
                    }
                    if capture.topLogprobs > 0 {
                        // Rank runners-up by the model's own distribution: a greedy policy is one-hot,
                        // so its ranking says nothing about the words the model almost chose.
                        let captureStart = Date()
                        measured.topLogprobs = Self.passMeasurement(rowLogits, pass: 0, token: token, top: capture.topLogprobs,
                                                                    tokenizer: tokenizer).topLogprobs
                        captureSeconds += Date().timeIntervalSince(captureStart)
                    }
                    record.logprob = measured
                }
                if probing, !passLogits.isEmpty {
                    let captureStart = Date()
                    record.passes = passLogits.enumerated().map { pass, values in
                        Self.passMeasurement(values[row, -1, 0...], pass: pass + 1, token: token,
                                             top: options.passTopLogprobs, tokenizer: tokenizer)
                    }
                    captureSeconds += Date().timeIntervalSince(captureStart)
                }
                lanes[laneIndex].records.append(record)
                if options.streamTokens {
                    progressHandler?(ChatProgress(stage: .generating, rawCompletionToken: record))
                }
                lanes[laneIndex].finish = Self.stopDecision(
                    lanes[laneIndex], options: options, stopSequences: request.stopSequences,
                    budget: context.budget, hardBudget: hardBudget)
            }

            let keep = rows.filter { lanes[active[$0]].finish == nil }
            guard let forward = next, !keep.isEmpty else {
                for laneIndex in active where lanes[laneIndex].finish == nil {
                    lanes[laneIndex].finish = (.length, nil)
                }
                break
            }
            if keep.count < active.count {
                cache = cache.selecting(rows: keep)
                let selected = MLXArray(keep.map(Int32.init))
                logits = forward.take(selected, axis: 0)
                passLogits = (probe?.passLogits ?? []).map { $0.take(selected, axis: 0) }
            } else {
                logits = forward
                passLogits = probe?.passLogits ?? []
            }
            active = keep.map { active[$0] }
        }

        let choices = lanes.map { lane -> RawCompletionChoice in
            let finish = lane.finish ?? (.length, nil)
            var text = lane.text
            if let sequence = finish.sequence, let range = text.range(of: sequence) {
                text = String(text[..<range.lowerBound])
            }
            return RawCompletionChoice(index: lane.index, text: text, finishReason: finish.reason,
                                       matchedStopSequence: finish.sequence, tokens: lane.records)
        }
        return Inkling2RawCompletionResult(choices: choices, decodeSeconds: Date().timeIntervalSince(start),
                                           firstTokenSeconds: firstTokenSeconds, logprobCaptureSeconds: captureSeconds)
    }

    /// Whether a continuation stops after its latest token, and why.
    private static func stopDecision(
        _ lane: Inkling2Lane, options: RawCompletionOptions, stopSequences: [String], budget: Int, hardBudget: Int
    ) -> (reason: ChatFinishReason, sequence: String?)? {
        if let match = TextGenerationStopSequences.firstMatch(in: lane.text, sequences: stopSequences) {
            return (.stopSequence, match.sequence)
        }
        let generated = lane.tokens.count
        if generated >= hardBudget { return (.length, nil) }
        switch options.stopMode {
        case .exact, .fork:
            return generated >= budget ? (.length, nil) : nil
        case .natural:
            return generated >= max(1, budget / 2) && endsAtBoundary(lane.text) ? (.stop, nil) : nil
        }
    }

    /// Whether text ends a sentence or a line, allowing closing quotes and brackets after the punctuation.
    static func endsAtBoundary(_ text: String) -> Bool {
        if text.hasSuffix("\n") { return true }
        let closers: Set<Character> = ["\"", "'", ")", "]", "\u{201D}", "\u{2019}", "*", "_"]
        var characters = text[...]
        while let last = characters.last, closers.contains(last) { characters = characters.dropLast() }
        guard let last = characters.last else { return false }
        return [".", "!", "?", "\u{2026}"].contains(last)
    }

    /// The chosen token's standing under an unmodified distribution: an earlier loop pass's, or with
    /// pass zero the final one.
    static func passMeasurement(_ logits: MLXArray, pass: Int, token: Int, top: Int,
                                tokenizer: any Tokenizer) -> RawCompletionPassLogprobs {
        let logProbabilities = logits.asType(.float32) - logSumExp(logits.asType(.float32), axis: -1, keepDims: true)
        let probabilities = exp(logProbabilities)
        let entropy = -(probabilities * logProbabilities).sum(axis: -1)
        let k = min(max(top, 1), logits.dim(-1))
        let indices = argPartition(-logProbabilities, kth: k - 1, axis: -1)[..<k].asType(.int32)
        let chosen = logProbabilities[token]
        eval(logProbabilities, entropy, indices, chosen)
        let ranked = indices.asArray(Int32.self).map(Int.init)
            .map { (id: $0, logprob: Double(logProbabilities[$0].item(Float.self))) }
            .sorted { $0.logprob > $1.logprob }
        return RawCompletionPassLogprobs(
            pass: pass, logprob: Double(chosen.item(Float.self)), entropy: Double(entropy.item(Float.self)),
            topLogprobs: ranked.map {
                ChatTopLogprob(tokenID: $0.id, token: tokenizer.decode(tokens: [$0.id]), rawLogprob: $0.logprob, policyLogprob: $0.logprob)
            })
    }
}

extension Inkling2Generator {
    /// Where a raw completion's prefill stores reusable prefixes. Continuing from a branch appends
    /// text whose first token can merge with the prompt's last ones, so a prefix a few tokens short
    /// of the end is what the next request usually shares.
    static func rawCompletionCheckpoints(total: Int, separateLastToken: Bool) -> Set<Int> {
        var checkpoints: Set<Int> = []
        if total > 32 { checkpoints.insert(total - 8) }
        if separateLastToken, total > 1 { checkpoints.insert(total - 1) }
        return checkpoints
    }

    /// The reply for a raw completion: the first continuation as the response, and all of them as choices.
    static func rawCompletionAttempt(_ result: Inkling2RawCompletionResult, request: ChatRequest, promptTokens: Int,
                                     loadSeconds: Double, prefillSeconds: Double, cacheReadTokens: Int) -> Attempt {
        let first = result.choices[0]
        let measured = first.tokens.compactMap(\.logprob)
        let logprobs = request.logprobCapture.isEnabled
            ? ChatLogprobDiagnostics(capture: request.logprobCapture, measuredTokens: measured,
                                     captureSeconds: result.logprobCaptureSeconds)
            : nil
        var response = ChatResponse(
            response: first.text, tokensGenerated: result.choices.reduce(0) { $0 + $1.tokens.count },
            timing: ChatTiming(loadSeconds: loadSeconds, prefillSeconds: prefillSeconds, decodeSeconds: result.decodeSeconds,
                               firstTokenSeconds: result.firstTokenSeconds, kvCacheMode: .default,
                               prefillKVCache: "bf16", decodeKVCache: "bf16"),
            promptTokens: promptTokens, finishReason: first.finishReason, logprobs: logprobs)
        response.matchedStopSequence = first.matchedStopSequence
        response.cacheReadTokens = cacheReadTokens
        response.rawCompletionChoices = result.choices
        return Attempt(response: response, reasoning: nil, text: first.text)
    }
}
