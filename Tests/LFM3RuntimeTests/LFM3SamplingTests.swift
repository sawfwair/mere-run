import MereRunDecode
import MereRunMLXTestSupport
@testable import MereRunLFM3Model
import MLX
import XCTest

final class LFM3SamplingTests: MLXTestCase {
    private let tree = LFM3Tree(.init(tokens: [0, 1, 2, 1], parents: [-1, 0, 0, 1],
                                     logProbabilities: [0, -1, -2, -3]))

    func testRepetitionUsesOnlyTheSelectedPathAndAppliesOnce() throws {
        let logits = MLXArray(Array(repeating: [Float(8), 10, 9, 6], count: 4).flatMap { $0 }, [4, 4])
        let config = GenerationConfig(temperature: 0, repetitionPenalty: 2, repetitionContextSize: 3)
        var sampler = LFM3Sampler(config: config, seed: 17)
        let choices = sampler.choices(logits: logits, history: [2, 3], tree: tree)
        // At row 1, token 2 fell outside the last three IDs. At row 2,
        // token 1 belongs to a sibling. The last row contains 1 twice.
        XCTAssertEqual(try (0..<4).map { try sampler.choose(choices, row: $0) }, [1, 2, 1, 2])
        XCTAssertEqual(logits[1, 1].item(Float.self), 10)
    }

    func testBansAndGeneratedOnlyAdditivePenalties() throws {
        let logits = MLXArray(Array(repeating: [Float(8), 10, 9, 12], count: 4).flatMap { $0 }, [4, 4])
        let config = GenerationConfig(temperature: 0, repetitionPenalty: nil, presencePenalty: 1,
                                      frequencyPenalty: 1, penaltyPromptTokenCount: 2, bannedTokens: [3])
        var sampler = LFM3Sampler(config: config, seed: 11)
        let choices = sampler.choices(logits: logits, history: [1, 1], tree: tree)
        XCTAssertEqual(try (0..<4).map { try sampler.choose(choices, row: $0) }, [1, 2, 1, 2])
    }

    func testSameTargetDrawsForASinglePathAndAFork() throws {
        for (topK, topP, minP) in [(3, Float(1), Float(0)), (0, 0.8, 0.1)] {
            let config = GenerationConfig(temperature: 0.7, topK: topK, topP: topP, minP: minP, repetitionPenalty: 1.1)
            var single = LFM3Sampler(config: config, seed: 31)
            var forked = single
            let scores = MLXArray([Float(3.1), 2.5, 2.8, 3.2], [1, 4])
            let batch = forked.choices(logits: broadcast(scores, to: [4, 4]), history: [3], tree: tree)
            let one = single.choices(logits: scores, history: [3, 0, 1, 1], tree: nil)
            for _ in 0..<32 {
                XCTAssertEqual(try forked.choose(batch, row: 3), try single.choose(one, row: 0))
            }
        }
    }

    func testReservedHistoryCommitsOnlyChosenRowsAcrossGrowth() {
        let cache = LFM3History(reservation: 2)
        func block(_ tokens: [Int]) -> MLXArray {
            broadcast(MLXArray(tokens).asType(.float16).reshaped(1, 1, tokens.count, 1),
                      to: [2, 4, tokens.count, 128])
        }
        _ = cache.stage(block([5, 6]))
        cache.commit()
        _ = cache.stage(block(tree.tokens))
        cache.commit(MLXArray([0, 2]))
        _ = cache.including(block([9, 10]))
        XCTAssertEqual(cache.past?[0, 0, 0..., 0].asArray(Int.self), [5, 6, 0, 2])
        _ = cache.stage(block([7]))
        cache.commit()
        XCTAssertEqual(cache.past?[1, 3, 0..., 127].asArray(Int.self), [5, 6, 0, 2, 7])
    }
}
