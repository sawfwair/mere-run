import Foundation
import MereRunDecode
import MLX

/// A request-local stream. The target consumes one draw per emitted token,
/// independent of tree shape, rejected proposals and other requests.
struct LFM3Sampler {
    let config: GenerationConfig
    var state: UInt64

    init(config: GenerationConfig, seed: UInt64?) {
        self.config = config
        state = seed ?? UInt64.random(in: .min ... .max)
    }

    mutating func draw() -> Double {
        state &+= 0x9e37_79b9_7f4a_7c15
        var z = state
        z = (z ^ (z >> 30)) &* 0xbf58_476d_1ce4_e5b9
        z = (z ^ (z >> 27)) &* 0x94d0_49bb_1331_11eb
        return Double((z ^ (z >> 31)) >> 11) * 0x1.0p-53
    }

    enum Choices {
        case greedy([Int])
        case ranked(ids: [Int32], logits: [Float], width: Int)
        case distribution([MLXArray])
    }

    /// Every row sees the same committed prefix plus the tokens on *its*
    /// path, including the anchor. Penalizing siblings changes the target law.
    func choices(logits: MLXArray, history: ArraySlice<Int>, tree: LFM3Tree?) -> Choices {
        let vocabulary = logits.dim(-1)
        let count = logits.dim(0)
        let raw = logits.asType(.float32)
        let values = tokenBanMask(vocabularySize: vocabulary, dtype: .float32, tokens: config.bannedTokens)
            .map { raw + $0 } ?? raw
        let useFull = config.temperature > 0 && (config.topK <= 0 || config.topK > 256
            || (config.topP > 0 && config.topP < 1) || config.minP > 0)
        let includeAll = config.presencePenalty != 0 || config.frequencyPenalty != 0
        let prefix = includeAll ? history : history.suffix(max(0, config.repetitionContextSize))
        func context(_ row: Int) -> MLXArray? {
            guard config.hasActivePenalties else { return nil }
            return MLXArray(Array(prefix) + (tree.map { t in t.paths[row].map { t.tokens[$0] } } ?? []))
        }
        if useFull {
            let distributions = (0..<count).map {
                samplingDistribution(logits: values[$0], config: config, previousTokenIndices: context($0), banMask: nil)
            }
            MLX.eval(distributions)
            return .distribution(distributions)
        }
        let scores: MLXArray
        if config.hasActivePenalties {
            scores = stacked((0..<count).map {
                applyingSamplingPenalties(values[$0], config: config, history: context($0))
            }, axis: 0)
        } else {
            scores = values
        }
        if config.temperature == 0 || config.topK == 1 {
            return .greedy(argMax(scores, axis: -1).asArray(Int.self))
        }
        let width = min(config.topK, vocabulary)
        let ids = argPartition(-scores, kth: width - 1, axis: -1)[0..., 0..<width].asType(.int32)
        let top = takeAlong(scores, ids, axis: -1)
        MLX.eval(ids, top)
        return .ranked(ids: ids.asArray(Int32.self), logits: top.asArray(Float.self), width: width)
    }

    mutating func choose(_ choices: Choices, row: Int) throws -> Int {
        switch choices {
        case .greedy(let tokens): return tokens[row]
        case .distribution(let rows):
            let probabilities = rows[row].asArray(Float.self)
            var remaining = draw()
            var last: Int?
            for (i, p) in probabilities.enumerated() where p > 0 {
                last = i
                remaining -= Double(p)
                if remaining < 0 { return i }
            }
            guard let last else { throw LFM3Error("empty target distribution") }
            return last
        case .ranked(let ids, let logits, let width):
            let range = (row * width)..<((row + 1) * width)
            // Stable token order makes the same seed independent of how a
            // backend partitions equal scores.
            let indices = range.sorted { ids[$0] < ids[$1] }
            guard let maximum = logits[range].max(), maximum.isFinite else {
                throw LFM3Error("non-finite target logits")
            }
            let weights = indices.map { exp(Double(logits[$0] - maximum) / Double(config.temperature)) }
            var remaining = draw() * weights.reduce(0, +)
            for (i, weight) in zip(indices, weights) {
                remaining -= weight
                if remaining < 0 { return Int(ids[i]) }
            }
            throw LFM3Error("invalid target distribution")
        }
    }
}
