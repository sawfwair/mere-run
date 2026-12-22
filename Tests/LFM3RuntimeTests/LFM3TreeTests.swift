import MereRunMLXTestSupport
@testable import MereRunLFM3Model
import MereRunTensor
import MLX
import XCTest

final class LFM3TreeTests: MLXTestCase {
    private func fork() -> LFM3Tree {
        LFM3Tree(.init(tokens: [10, 20, 30, 40, 50], parents: [-1, 0, 0, 1, 2],
                       logProbabilities: [0, -0.1, -1, -1.1, -1.2]))
    }

    func testAttentionAndConvolutionRespectBranchAndWindow() {
        let tree = fork()
        XCTAssertEqual(tree.depths, [0, 1, 1, 2, 2])
        XCTAssertEqual(Array(tree.convolutionRows.suffix(7)), [2, 3, 4, 5, 6, 8, 10])
        XCTAssertEqual(Array(tree.visibility(prefix: 2).suffix(7)), [true, true, true, false, true, false, true])
        XCTAssertEqual(Array(tree.visibility(prefix: 2, window: 2).suffix(7)), [false, false, false, false, true, false, true])
        let layout = LFM3Layout(offset: 257, count: 5, tree: tree)
        XCTAssertEqual(layout.positions?.asArray(Int.self), [257, 258, 258, 259, 259])
    }

    func testOneTargetDrawPerOutputAndNonContiguousCommit() {
        let tree = fork()
        var draws = [Int]()
        var outputs = [Int]()
        let result = tree.walk(choose: { row in
            draws.append(row)
            return [30, 99, 50, 99, 123][row]
        }, emit: { outputs.append($0); return true })
        XCTAssertEqual(draws, [0, 2, 4])
        XCTAssertEqual(outputs, [30, 50, 123])
        XCTAssertEqual(result, .init(committed: [0, 2, 4], following: 123))

        let history = LFM3History()
        _ = history.stage(MLXArray([1, 2], [2, 1]))
        history.commit()
        _ = history.stage(MLXArray(tree.tokens, [5, 1]))
        history.commit(MLXArray(result.committed))
        XCTAssertEqual(history.past?.asArray(Int.self), [1, 2, 10, 30, 50])
    }

    func testMissAndStopNeverConsumeSiblingLogits() {
        let tree = fork()
        let miss = tree.walk(choose: { _ in 1234 }, emit: { _ in true })
        XCTAssertEqual(miss, .init(committed: [0], following: 1234))
        var visited = [Int]()
        let stop = tree.walk(choose: { row in visited.append(row); return 30 }, emit: { _ in false })
        XCTAssertEqual(stop, .init(committed: [0, 2], following: nil))
        XCTAssertEqual(visited, [0])
    }

    func testBestFirstProposalUsesConditionalPathProbability() {
        // 0.6 * 0.55 and 0.6 * 0.45 both lose to the second sibling.
        let tree = DFlash2CandidateSelector.buildTree(anchor: 0, candidates: [1, 2, 3, 4],
            scores: [0.6, 0.4, 0.6, 0.4, 0.55, 0.45, 0.01, 0.99].map { log(Float($0)) },
            depthCount: 2, candidateCount: 2, nodeBudget: 3)
        XCTAssertEqual(tree.tokens, [0, 1, 2, 4])
        XCTAssertEqual(tree.parents, [-1, 0, 0, 2])
    }
}
