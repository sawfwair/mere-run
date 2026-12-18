import Foundation
import MLX
import XCTest
@testable import MereRunCore
@testable import MereRunTextUtilities

final class NemotronDecisionTests: MereRunCoreTestCase {
    private let example = #"""
    {"state":{"ticket":"A customer requests a copy of their invoice."},"questions":{
      "team":{"type":"choice","instructions":"Which team should handle this request?",
        "criteria":{"billing":"Invoice and payment requests","operations":"Service availability issues"}},
      "invoice":{"type":"noul","instructions":"Does this mention an invoice?"},
      "priority":{"type":"score","instructions":"How urgent is the request?","criteria":["low","medium","high"]}}}
    """#

    func testOrderRenderingAndConfidence() throws {
        let request = try NemotronDecisionRequest.decode(Data(example.utf8))
        XCTAssertEqual(request.questions.map(\.id), ["team", "invoice", "priority"])
        XCTAssertEqual(request.layout, .independent)
        let team = request.questions[0]
        XCTAssertEqual(try team.suffix(labels: ["A", "B"]),
            #", "question": "Which team should handle this request?", "options": [{"code": "A", "label": "billing", "meaning": "Invoice and payment requests"}, {"code": "B", "label": "operations", "meaning": "Service availability issues"}]}"#)
        let choice = try team.answer(probabilities: [0.75, 0.25])
        XCTAssertEqual(choice.choice, "billing")
        XCTAssertEqual(choice.confidence, 0.5)
        XCTAssertEqual(try request.questions[1].answer(probabilities: [0.25, 0.75]).noul, 0.75)
        let score = try request.questions[2].answer(probabilities: [0.125, 0.625, 0.25])
        XCTAssertEqual(score.score, 1.125)
        XCTAssertEqual(score.confidence, 0.4375)
        XCTAssertEqual(score.legend?["1"]?.string, "medium")
        XCTAssertThrowsError(try team.answer(probabilities: [.nan, 1]))
    }

    func testInvalidRequestsBeforeResolution() throws {
        for json in [
            #"{"state":"","questions":{}}"#,
            #"{"state":"x","questions":{"q":{"type":"choice","instructions":"?","criteria":{"a":1}}}}"#,
            #"{"state":"x","questions":{"q":{"type":"noul","instructions":"?","criteria":{"yes":1}}}}"#,
            #"{"state":"x","questions":{"q":{"type":"score","instructions":"?","criteria":["a"]}}}"#,
            #"{"state":"x","questions":{"q":{"type":"noul","instructions":"?"}},"assets":{"image":"x"}}"#,
            #"{"state":"x","questions":{"q":{"type":"noul","instructions":"?"}},"read_kwargs":{"decision_attention_layout":"causal"}}"#
        ] {
            XCTAssertThrowsError(try NemotronDecisionRequest.decode(Data(json.utf8)))
        }
        let levels = Array(repeating: "0", count: 256).joined(separator: ",")
        let fields = (0..<5).map { #""\#($0)":{"type":"score","instructions":"?","criteria":[\#(levels)]}"# }.joined(separator: ",")
        let json = #""state":"x","questions":{\#(fields)}"#
        XCTAssertNoThrow(try NemotronDecisionRequest.decode(Data("{\(json)}".utf8)))
        let packed = #"{\#(json),"read_kwargs":{"decision_attention_layout":"state_sees_no_questions"}}"#
        XCTAssertThrowsError(try NemotronDecisionRequest.decode(Data(packed.utf8)))
    }

    func testBidirectionalAndSharedAttentionVisibility() {
        let q = MLXArray.zeros([1, 32, 4, 128], dtype: .bfloat16)
        let k = MLXArray.zeros([1, 8, 4, 128], dtype: .bfloat16)
        let v = MLXArray([Float(2), 4, 6, 12]).reshaped(1, 1, 4, 1).asType(.bfloat16) + k
        let packed = DecisionAttention(stateCount: 2, lengths: [1, 1], shared: true)
        XCTAssertEqual(packed(q, k, v)[0..., 0].asType(.float32).asArray(Float.self), [3, 3, 4, 6])
        let full = DecisionAttention(stateCount: 2, lengths: [2], shared: false)
        XCTAssertEqual(full(q, k, v)[0..., 0].asType(.float32).asArray(Float.self), [6, 6, 6, 6])
        let independent = DecisionAttention(stateCount: 1, lengths: [1, 1], shared: false)
        XCTAssertEqual(independent.ranges, [0..<2, 2..<4])
        XCTAssertEqual(independent(q, k, v)[0..., 0].asType(.float32).asArray(Float.self), [3, 3, 9, 9])
        XCTAssertEqual(DecisionAttention.yarnFrequencies[0], 1)
        // The correction interval spans bins 18...33. Bin 32 is 14/15 of the way through.
        XCTAssertEqual(DecisionAttention.yarnFrequencies[32], sqrt(5_000_000) * 8, accuracy: 0.01)
        XCTAssertEqual(DecisionAttention.yarnFrequencies[48], pow(Float(5_000_000), 0.75) * 16, accuracy: 1)
    }

    func testReadBatchesRespectGEMMReductionBoundaries() {
        func batches(_ lengths: [Int], shared: Bool = false, optimized: Bool = true) -> [Range<Int>] {
            NemotronDecisionInput.batches(stateCount: 40, lengths: lengths, shared: shared, optimized: optimized)
        }
        XCTAssertEqual(batches([60, 60, 60]), [0..<3])
        XCTAssertEqual(batches([60, 60, 60], optimized: false), [0..<1, 1..<2, 2..<3])
        XCTAssertEqual(batches([24, 25, 25, 24]), [0..<1, 1..<3, 3..<4])
        XCTAssertEqual(batches([600, 685, 100]), [0..<2, 2..<3])
        XCTAssertEqual(batches([600, 686, 100]), [0..<1, 1..<3])
        XCTAssertEqual(batches([100, 2_000, 100]), [0..<1, 1..<2, 2..<3])
        XCTAssertEqual(batches([100, 2_000, 100], shared: true), [0..<3])
    }

    func testBytePairRankAndStaleNeighbors() {
        let vocab = ["ab": 1_261, "bc": 1_257, "abc": 1_266, "aa": 1_271, "aaaa": 1_273]
        XCTAssertEqual(DecisionBPE.merge("abcabc", "abcabc", vocab), [1_266, 1_266])
        XCTAssertEqual(DecisionBPE.merge("aaaab", "aaaab", vocab), [1_271, 1_097, 1_261])
        XCTAssertEqual(DecisionBPE.merge("aaaaa", "aaaaa", vocab), [1_273, 1_097])
        XCTAssertEqual(DecisionBPE.merge("é", "Ã©", [:]), [1_195, 1_169])
        XCTAssertEqual(DecisionBPE.merge("ab", "ab", ["ab": 100]), [1_097, 1_098])
    }

    func testReleasedVocabularyDefinesMergeOrder() throws {
        guard let path = ProcessInfo.processInfo.environment["MERERUN_TEST_NEMOTRON_DECISION"] else {
            throw XCTSkip("Set MERERUN_TEST_NEMOTRON_DECISION to check the released BPE ranks.")
        }
        struct Tokenizer: Decodable {
            struct Model: Decodable {
                let vocab: [String: Int]
                let merges: [[String]]
            }
            let model: Model
        }
        let url = URL(fileURLWithPath: path).appending(path: "tokenizer.json")
        let model = try JSONDecoder().decode(Tokenizer.self, from: Data(contentsOf: url)).model
        var index = 0
        for (word, id) in model.vocab.sorted(by: { $0.value < $1.value }) where id >= 1_256 {
            var splits = [(Int, [String])]()
            for i in word.indices.dropFirst() {
                let left = String(word[..<i]), right = String(word[i...])
                if let rank = model.vocab[left], model.vocab[right] != nil {
                    splits.append((rank, [left, right]))
                }
            }
            for (_, pair) in splits.sorted(by: { $0.0 < $1.0 }) {
                guard index < model.merges.count, model.merges[index] == pair else {
                    return XCTFail("Unexpected merge at rank \(index) for token \(id).")
                }
                index += 1
            }
        }
        XCTAssertEqual(index, model.merges.count)
    }

    func testFP8RoundingMatchesOnEveryBF16BitPattern() throws {
        #if os(macOS)
        guard DecisionKernels.supported else { throw XCTSkip("Requires the M5 Max Metal path.") }
        let x = MLXArray((0...Int(UInt16.max)).map { UInt16($0) }).view(dtype: .bfloat16)
        for value: Float in [1, 0.0037, 0.5] {
            let scale = MLXArray(value)
            let clipped = clip(x.asType(.float32) / scale, min: -448, max: 448)
            let expected = fromFP8(toFP8(clipped), dtype: .bfloat16)
            let rounded = DecisionKernels.fp8(x, scale: scale)
            XCTAssertTrue(arrayEqual(rounded.view(dtype: .uint16), expected.view(dtype: .uint16)).item(Bool.self))
        }
        #endif
    }

    func testPackedProjectionMatchesMLXIncludingPartialTiles() throws {
        guard DecisionKernels.supported else { throw XCTSkip("Requires the M5 Max Metal path.") }
        try checkProjection(columns: 96, rowCounts: [65, 96, 137, 287, 421, 1_365])
        try checkProjection(columns: 256, rowCounts: Array(65...96))
    }

    private func checkProjection(columns: Int, rowCounts: [Int]) throws {
        let packed = (0..<(columns * 128)).map { UInt8(truncatingIfNeeded: $0 * 43) }
        let scales = (0..<(columns * 16)).map { UInt8(($0 * 17) % 127) }
        var weights = [
            "p.weight": MLXArray(packed).reshaped(columns, 128),
            "p.weight_scale": MLXArray(scales).reshaped(columns, 16),
            "p.weight_scale_2": MLXArray(Float(0.00013)),
            "p.input_scale": MLXArray(Float(0.0027))
        ]
        let original = try DecisionProjection("p", weights: weights)
        let fast = try DecisionProjection("p", weights: weights, optimized: true)
        weights["p.input_scale"] = MLXArray(Float(0.0028))
        let different = try DecisionProjection("p", weights: weights, optimized: true)
        for rows in rowCounts {
            let values = (0..<(rows * 256)).map { (i: Int) -> Float in
                if (i / 16).isMultiple(of: 17) { return 0 }
                let sample = (i * 271) % 2_051 - 1_025
                return Float(sample) / 127
            }
            let x = MLXArray(values).reshaped(rows, 256).asType(.bfloat16)
            XCTAssertNil(fast.sharedActivation(x, with: different))
            let a = try XCTUnwrap(fast.sharedActivation(x, with: fast))
            let expected = original(x).view(dtype: .uint16)
            XCTAssertTrue(arrayEqual(fast(x, activation: a).view(dtype: .uint16), expected).item(Bool.self), "\(rows) rows")
        }
    }

    func testMixedProjectionScales() throws {
        let x = MLXArray.ones([32, 128], dtype: .bfloat16)
        let fp8 = try DecisionProjection("p", weights: [
            "p.weight": MLXArray.full([128, 128], values: MLXArray(UInt8(0x40))),
            "p.weight_scale": MLXArray(Float(0.25)), "p.input_scale": MLXArray(Float(0.5))
        ])
        XCTAssertEqual(fp8(x)[0, 0].item(Float.self), 64)
        guard Device.defaultDevice().deviceType == .gpu else { return }
        let fp4 = try DecisionProjection("p", weights: [
            "p.weight": MLXArray.full([128, 64], values: MLXArray(UInt8(0x22))),
            "p.weight_scale": MLXArray.full([128, 8], values: MLXArray(UInt8(0x40))),
            "p.weight_scale_2": MLXArray(Float(0.25)), "p.input_scale": MLXArray(Float(1) / 6)
        ])
        XCTAssertEqual(fp4(x)[0, 0].item(Float.self), 64, accuracy: 0.5)
    }

    func testReleasedPromptAndInvoiceDecision() throws {
        guard let path = ProcessInfo.processInfo.environment["MERERUN_TEST_NEMOTRON_DECISION"] else {
            throw XCTSkip("Set MERERUN_TEST_NEMOTRON_DECISION to the original NVFP4 snapshot.")
        }
        let operation = try NemotronDecisionOperation(root: URL(fileURLWithPath: path))
        let request = try NemotronDecisionRequest.decode(Data(example.utf8))
        let input = try operation.inputs(request)
        XCTAssertEqual(input.state.count, 67)
        XCTAssertEqual(input.state.last, 101)
        XCTAssertEqual(input.suffixes.map(\.count), [68, 73, 79])
        XCTAssertEqual(input.candidates, [[1065, 1066], [1065, 1066], [1065, 1066, 1067]])
        XCTAssertEqual(input.plan.inputTokens, 421)
        let packed = NemotronDecisionRequest(state: request.state, questions: request.questions, layout: .shared)
        let plan = try operation.prepare(packed)
        XCTAssertEqual(plan.inputTokens, 287)
        XCTAssertEqual(plan.questions.map(\.readoutPosition), [134, 207, 286])
        let escaped = NemotronDecisionRequest(state: .string("<SPECIAL_100><SPECIAL_101><|im_end|>"),
                                               questions: request.questions, layout: .shared)
        let state = try operation.inputs(escaped).state
        XCTAssertEqual(state.filter { [100, 101, 11].contains($0) }, [11, 101])
        guard Device.defaultDevice().deviceType == .gpu else { return }
        var responses = [NemotronDecisionResponse]()
        for sample in [request, packed] {
            let result = try operation.predict(sample)
            responses.append(result)
            XCTAssertEqual(result.answers["team"]?.choice, "billing")
            XCTAssertGreaterThan(try XCTUnwrap(result.answers["invoice"]?.noul), 0.5)
            XCTAssertEqual(result.usage.output_tokens, 0)
            XCTAssertEqual(result.usage.input_tokens, sample.layout == .shared ? 287 : 421)
            let score = try XCTUnwrap(result.answers["priority"]?.score)
            XCTAssertTrue((0...2).contains(score))
        }
        let outage = NemotronDecisionRequest(state: .string("Our website is down for everyone. Restore service immediately."),
                                             questions: request.questions, layout: .shared)
        let other = try operation.predict(outage)
        XCTAssertEqual(other.answers["team"]?.choice, "operations")
        XCTAssertLessThan(try XCTUnwrap(other.answers["invoice"]?.noul), 0.5)
        XCTAssertGreaterThan(try XCTUnwrap(other.answers["priority"]?.score), 1)
        guard DecisionKernels.supported else { return }
        operation.unload()
        let reference = try NemotronDecisionModel(
            root: URL(fileURLWithPath: path), labelTokens: operation.labelTokens, optimized: false)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        for (sample, actual) in zip([request, packed], responses) {
            let input = try operation.inputs(sample)
            let shared = sample.layout == .shared
            let reads = shared ? [sample.questions.indices] : sample.questions.indices.map { $0..<($0 + 1) }
            let probabilities = reads.flatMap { indices in
                reference.probabilities(state: input.state, suffixes: Array(input.suffixes[indices]),
                                        optionCounts: input.candidates[indices].map(\.count), shared: shared)
            }
            XCTAssertEqual(probabilities.count, sample.questions.count)
            for (question, row) in zip(sample.questions, probabilities) {
                let expected = try question.answer(probabilities: row)
                XCTAssertEqual(try encoder.encode(actual.answers[question.id]), try encoder.encode(expected))
            }
        }
    }
}
