import AudioCore
import Foundation
import MLX
@preconcurrency import Tokenizers

enum CohereASRAlignment {
    static func align(_ words: [String], tokenizer: any Tokenizer, ctc: MLXArray, boundaries: MLXArray,
                      settings: CohereASRProcessor, sampleOffset: Int) throws -> [ASRTokenAlignment] {
        guard let blank = tokenizer.convertTokenToId("▁"), (0..<ctc.dim(2)).contains(blank) else {
            throw CohereASRError.tokenizer
        }
        let targets = words.compactMap { word -> (String, [Int])? in
            let normalized = word.precomposedStringWithCompatibilityMapping.folding(options: .caseInsensitive, locale: nil)
            let labels = tokenizer.encode(text: normalized, addSpecialTokens: false).filter { $0 != blank }
            return labels.isEmpty ? nil : (word, labels)
        }
        let labels = targets.flatMap(\.1)
        guard labels.allSatisfy({ (0..<ctc.dim(2)).contains($0) }) else { throw CohereASRError.tokenizer }
        guard !labels.isEmpty else { return [] }
        let framesCTC = ctc.dim(1)
        let repeats = zip(labels, labels.dropFirst()).filter { $0 == $1 }.count
        let minimumFrames = labels.count + repeats
        guard minimumFrames <= framesCTC * 2 else { return [] }
        // Very rapid speech can need more CTC steps than the 80 ms head provides.
        let repetitions = minimumFrames > framesCTC ? 2 : 1
        let states = [blank] + labels.flatMap { [$0, blank] }
        let gathered = ctc[0].take(MLXArray(states), axis: 1).asType(.float32)
        let emissions = repeated(gathered, count: repetitions, axis: 0).asArray(Float.self)
        guard let spans = try labelSpans(emissions, states: states, frames: framesCTC * repetitions) else { return [] }
        let frameStep = settings.subsamplingFactor / repetitions
        let frames = boundaries.dim(1)
        var label = 0
        let anchors = targets.map { _, wordLabels -> Range<Int> in
            let start = spans[label].lowerBound * frameStep
            label += wordLabels.count
            let end = min(frames, spans[label - 1].upperBound * frameStep)
            return start..<end
        }
        let scores = boundaries.asType(.float32).asArray(Float.self)
        let refined = try refine(anchors, scores: scores, settings: settings) ?? anchors
        let hop = Double(settings.featureExtractor.hopLength) / Double(settings.featureExtractor.samplingRate)
        let offset = Double(sampleOffset) / Double(settings.featureExtractor.samplingRate)
        return zip(targets, refined).map { target, range in
            ASRTokenAlignment(text: target.0, startSeconds: offset + Double(range.lowerBound) * hop,
                              durationSeconds: Double(range.count) * hop)
        }
    }

    /// Viterbi over blank-interleaved CTC labels. Emissions are logits, so the omitted
    /// per-frame softmax denominator is constant for every candidate path.
    static func labelSpans(_ emissions: [Float], states: [Int], frames: Int) throws -> [Range<Int>]? {
        let count = states.count
        var previous = [Float](repeating: -.infinity, count: count)
        previous[0] = 0
        var back = [UInt8](repeating: 0, count: frames * count)
        for frame in 0..<frames {
            try Task.checkCancellation()
            var current = [Float](repeating: -.infinity, count: count)
            for state in states.indices {
                var source = state
                if state > 0, previous[state - 1] > previous[source] { source = state - 1 }
                if state > 1, !state.isMultiple(of: 2), states[state] != states[state - 2],
                   previous[state - 2] > previous[source] { source = state - 2 }
                let index = frame * count + state
                current[state] = emissions[index] + previous[source]
                back[index] = UInt8(state - source)
            }
            previous = current
        }
        var state = previous[count - 1] > previous[count - 2] ? count - 1 : count - 2
        guard previous[state].isFinite else { return nil }
        var spans = [Range<Int>](repeating: 0..<0, count: count / 2)
        for frame in stride(from: frames - 1, through: 0, by: -1) {
            if !state.isMultiple(of: 2) {
                let existing = spans[state / 2]
                spans[state / 2] = frame..<(existing.isEmpty ? frame + 1 : existing.upperBound)
            }
            state -= Int(back[frame * count + state])
        }
        return spans
    }

    private struct Boundary {
        let start: Int
        let values: [Float]
        let back: [Int]
    }

    /// Each boundary searches a bounded window around its CTC anchor. A running
    /// prefix maximum enforces monotonicity and the minimum word length.
    private static func refine(_ anchors: [Range<Int>], scores: [Float], settings: CohereASRProcessor) throws -> [Range<Int>]? {
        var history: [Boundary] = []
        let frames = scores.count / 2
        for (index, anchor) in anchors.flatMap({ [$0.lowerBound, $0.upperBound] }).enumerated() {
            try Task.checkCancellation()
            let isEnd = !index.isMultiple(of: 2)
            let start = max(0, anchor - settings.wordBoundaryWindowFrames)
            let end = min(frames, anchor + settings.wordBoundaryWindowFrames)
            var values: [Float] = []
            var sources: [Int] = []
            let previous = history.last
            var cursor = 0
            var best = -Float.infinity
            var bestIndex = 0
            for position in start...end {
                let raw = scores[2 * min(position, frames - 1) + (isEnd ? 1 : 0)]
                let logProbability = min(raw, 0) - log1p(exp(-abs(raw)))
                let score = logProbability - settings.wordBoundaryPenalty * Float(abs(position - anchor))
                if let previous {
                    let latest = position - (isEnd ? settings.wordBoundaryMinDurationFrames : 0)
                    while cursor < previous.values.count, previous.start + cursor <= latest {
                        if previous.values[cursor] >= best {
                            best = previous.values[cursor]
                            bestIndex = cursor
                        }
                        cursor += 1
                    }
                }
                values.append(previous == nil ? score : best + score)
                sources.append(bestIndex)
            }
            guard values.contains(where: \.isFinite) else { return nil }
            history.append(Boundary(start: start, values: values, back: sources))
        }
        guard let final = history.last, var index = final.values.firstIndex(of: final.values.max() ?? -.infinity) else { return nil }
        var path: [Int] = []
        for boundary in history.reversed() {
            path.append(boundary.start + index)
            index = boundary.back[index]
        }
        path.reverse()
        return anchors.indices.map { path[2 * $0]..<path[2 * $0 + 1] }
    }
}
