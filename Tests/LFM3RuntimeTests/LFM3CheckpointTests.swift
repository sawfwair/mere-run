import Foundation
import MereRunDecode
import MereRunMLXTestSupport
import MereRunTensor
@testable import MereRunLFM3Model
import MLX
import XCTest

final class LFM3CheckpointTests: MLXTestCase {
    static let prompt = [124894, 124899, 5922, 207, 2992, 355, 278, 5205, 302, 3980, 39, 124900,
                         207, 124899, 63514, 207, 124901, 124902]
    // Write a Python function for merge sort and explain its time complexity.
    static let code = [124894, 124899, 5922, 207, 22497, 267, 21516, 1446, 374, 33237, 4625, 309,
                       6986, 851, 893, 16318, 22, 124900, 207, 124899, 63514, 207, 124901, 124902]

    func testDecodeThroughput() throws {
        let env = ProcessInfo.processInfo.environment
        guard let repeats = Int(env["MERERUN_TEST_LFM3_BENCH"] ?? ""), repeats > 0 else {
            throw XCTSkip("Set MERERUN_TEST_LFM3_BENCH to the number of measurement rounds")
        }
        let model = try LFM3Model(root: root(), variant: .text, enableDraft: true,
            useMetal: env["MERERUN_TEST_LFM3_MLX_ONLY"] != "1")
        let temperature = Float(env["MERERUN_TEST_LFM3_TEMPERATURE"] ?? "") ?? 0.1
        let config = GenerationConfig(maxTokens: 256, temperature: temperature, topK: 50, topP: 1,
                                      repetitionPenalty: temperature == 0 ? 1 : 1.1, repetitionContextSize: 64)
        var baseline = [Int]()
        for index in 0...repeats {
            for nodes in index.isMultiple(of: 2) ? [0, 15] : [15, 0] {
                let run = try model.generate(prompt: Self.code, config: config, seed: 42, nodes: nodes)
                if baseline.isEmpty { baseline = run.tokens }
                let matched = zip(baseline, run.tokens).prefix(while: ==).count
                let rate = Double(run.tokens.count - 1) / run.stats.decodeSeconds
                let result = "sample=\(index) nodes=\(nodes) tokens=\(run.tokens.count) matched=\(matched)"
                let timing = "seconds=\(run.stats.decodeSeconds) rounds=\(run.stats.rounds) rate=\(rate)"
                FileHandle.standardError.write(Data("LFM3 \(result) \(timing)\n".utf8))
                if run.stats.backend == .metal { XCTAssertEqual(run.tokens, baseline) }
                XCTAssertGreaterThan(run.tokens.count, 1)
                XCTAssertGreaterThan(run.stats.decodeSeconds, 0)
            }
        }
    }

    private func root(_ variant: LFM3Variant = .text) throws -> URL {
        let name = variant == .text ? "MERERUN_TEST_LFM3_ROOT" : "MERERUN_TEST_LFM3_VL_ROOT"
        guard let path = ProcessInfo.processInfo.environment[name] else { throw XCTSkip("Set \(name) to an installed model") }
        let url = URL(fileURLWithPath: path)
        XCTAssertEqual(try LFM3Variant.read(from: url.appending(path: "config.json")), variant)
        return url
    }

    func testLongDocumentRetrieval() throws {
        let length = ProcessInfo.processInfo.environment["MERERUN_TEST_LFM3_LONG"]
        guard length == "1" || length == "full" else {
            throw XCTSkip("Set MERERUN_TEST_LFM3_LONG=1 for the draft context or full for the target context")
        }
        let model = try LFM3Model(root: root(), variant: .text, enableDraft: true)
        // A six-digit access code inside an unrelated document. The query
        // at the end requests the code only, without a thinking prefix.
        let start = [124894, 124899, 5922, 207, 53, 17437, 1133, 532, 3978, 318]
        let line = [597, 7507, 10295, 2755, 278, 20109, 309, 16015, 918, 278, 19367, 14731, 318]
        let fact = [597, 2696, 4713, 374, 278, 6542, 117323, 355, 229, 25080, 32292, 318]
        let end = [207, 2992, 355, 278, 2696, 4713, 374, 278, 6542, 117323, 39, 41774, 415, 1049, 278,
                   3749, 40587, 22, 124900, 207, 124899, 63514, 207, 124901, 124902]
        let sizes = length == "full" ? [131_072, 262_144] : [16_384, 32_768, 32_800]
        for size in sizes {
            let lines = (size - 16 - start.count - fact.count - end.count) / line.count
            var prompt = start
            for i in 0..<lines {
                if i == lines / 3 { prompt += fact }
                prompt += line
            }
            prompt += end
            let config = GenerationConfig(maxTokens: 16, temperature: 0, repetitionPenalty: nil)
            let result = try model.generate(prompt: prompt, config: config, seed: 42)
            XCTAssertEqual(result.stats.nodes, size > LFM3Variant.draftContext ? 0 : 15)
            XCTAssertTrue(result.tokens.starts(with: [25080, 32292]), "retrieval at \(prompt.count) returned \(result.tokens)")
        }
    }

    func testGenerationLimitStopAndReuse() throws {
        let model = try LFM3Model(root: root(), variant: .text, enableDraft: true)
        let config = GenerationConfig(maxTokens: 21, temperature: 0)
        let reference = try model.generate(prompt: Self.code, config: config, seed: 42, nodes: 0)
        var emitted = [Int]()
        let partial = try model.generate(prompt: Self.code, config: config, seed: 42, nodes: 7) {
            emitted.append($0)
            return emitted.count < 4
        }
        XCTAssertEqual(partial.tokens, emitted)
        XCTAssertEqual(emitted, Array(reference.tokens.prefix(4)))
        XCTAssertTrue(partial.ended)
        XCTAssertLessThanOrEqual(partial.stats.accepted, 3)
        let again = try model.generate(prompt: Self.code, config: config, seed: 42, nodes: 7)
        XCTAssertEqual(again.tokens, reference.tokens)
        XCTAssertEqual(again.tokens.count, 21)
        XCTAssertFalse(again.ended)
        XCTAssertLessThanOrEqual(again.stats.drafted, again.stats.rounds * 7)
        let one = try model.generate(prompt: Self.code, config: .init(maxTokens: 1, temperature: 0), seed: 42)
        XCTAssertEqual(one.tokens, Array(reference.tokens.prefix(1)))
        XCTAssertEqual(one.stats.rounds, 0)
        XCTAssertEqual(one.stats.nodes, 0)
        XCTAssertThrowsError(try model.generate(prompt: Self.code, config: config, seed: 42, nodes: 15) { token in
            if token == reference.tokens[1] { throw CancellationError() }
            return true
        }) { XCTAssertTrue($0 is CancellationError) }
    }

    func testDraftedTextMatchesTarget() throws {
        let model = try LFM3Model(root: root(), variant: .text, enableDraft: true)
        for temperature in [Float(0), 0.1] {
            let config = GenerationConfig(maxTokens: 64, temperature: temperature, topK: 50, topP: 1,
                repetitionPenalty: 1.1, repetitionContextSize: 64)
            let plain = try model.generate(prompt: Self.prompt, config: config, seed: 42, nodes: 0)
            let speculative = try model.generate(prompt: Self.prompt, config: config, seed: 42)
            XCTAssertEqual(speculative.tokens, plain.tokens)
            XCTAssertEqual(speculative.ended, plain.ended)
            XCTAssertTrue(plain.tokens.contains(4741) || plain.tokens.contains(41176), "expected Paris in \(plain.tokens)")
            XCTAssertGreaterThan(speculative.stats.accepted, 0)
            XCTAssertEqual(plain.stats.drafted, 0)
            XCTAssertEqual(plain.stats.treeRounds, 0)
            XCTAssertGreaterThan(speculative.stats.treeRounds, 0)
            XCTAssertEqual(plain.stats.backend, speculative.stats.backend)
            XCTAssertLessThan(speculative.stats.rounds, plain.stats.rounds)
        }
    }

    func testVisionRecognizesBothColorsWithAndWithoutDraft() throws {
        let model = try LFM3Model(root: root(.vision), variant: .vision, enableDraft: true)
        let grid = try LFM3ImageGrid(width: 128, height: 128)
        XCTAssertEqual(grid.tokens, 64)
        let prompt = [124894, 124899, 5922, 207, 125009] + Array(repeating: 125030, count: grid.tokens)
            + [125010, 2992, 355, 278, 1619, 3599, 296, 532, 4145, 39, 124900, 207, 124899, 63514, 207, 124901, 124902]
        let config = GenerationConfig(maxTokens: 40, temperature: 0)
        for (channel, token) in [(0, 2959), (2, 6542)] {
            var pixels = [UInt8](repeating: 0, count: grid.width * grid.height * 4)
            for offset in stride(from: 0, to: pixels.count, by: 4) {
                pixels[offset + channel] = 255
                pixels[offset + 3] = 255
            }
            let features = try model.encodeImage(grid: grid, rgba: pixels)
            XCTAssertEqual(features.shape, [64, 2048])
            let plain = try model.generate(prompt: prompt, imageFeatures: [features], config: config, seed: 42, nodes: 0)
            let drafted = try model.generate(prompt: prompt, imageFeatures: [features], config: config, seed: 42)
            XCTAssertEqual(drafted.tokens, plain.tokens)
            XCTAssertTrue(plain.tokens.contains(token), "expected color in \(plain.tokens)")
            XCTAssertGreaterThan(drafted.stats.accepted, 0)
        }
    }

    func testVisionPreservesLeftAndRightAcrossSpatialMerging() throws {
        let model = try LFM3Model(root: root(.vision), variant: .vision, enableDraft: true)
        let grid = try LFM3ImageGrid(width: 512, height: 256)
        // Ask for the colors on the left and right, in that order.
        let prompt = [124894, 124899, 5922, 207, 125009] + Array(repeating: 125030, count: grid.tokens)
            + [125010, 2992, 3599, 355, 278, 2690, 3810, 309, 1119, 3599, 355, 278, 1583, 3810, 39, 3773, 375, 1049,
               415, 278, 1046, 10776, 296, 2690, 310, 1583, 2064, 22, 124900, 207, 124899, 63514, 207, 124901, 124902]
        let red = [1096, 2959, 15684, 4647], blue = [24475, 6542, 30965, 10900]
        for redFirst in [true, false] {
            var pixels = [UInt8](repeating: 0, count: grid.width * grid.height * 4)
            for i in 0..<(grid.width * grid.height) {
                let left = i % grid.width < grid.width / 2
                pixels[4 * i + (left == redFirst ? 0 : 2)] = 255
                pixels[4 * i + 3] = 255
            }
            let features = try model.encodeImage(grid: grid, rgba: pixels)
            let result = try model.generate(prompt: prompt, imageFeatures: [features],
                                            config: .init(maxTokens: 24, temperature: 0), seed: 42)
            let redIndex = try XCTUnwrap(result.tokens.firstIndex(where: red.contains), "\(result.tokens)")
            let blueIndex = try XCTUnwrap(result.tokens.firstIndex(where: blue.contains), "\(result.tokens)")
            XCTAssertEqual(redIndex < blueIndex, redFirst)
        }
    }

    #if os(macOS)
    func testMetalTargetScoresAgreeOnEverySelectedRow() throws {
        guard LFM3MetalQ4.supported else { throw XCTSkip("Requires Apple family 10 Metal") }
        let model = try LFM3Model(root: root(), variant: .text, enableDraft: false)
        let weights = try XCTUnwrap(model.native)
        XCTAssertNil(model.draft)
        XCTAssertNil(weights.draft)
        let config = GenerationConfig(maxTokens: 24, temperature: 0, repetitionPenalty: nil)
        XCTAssertEqual(LFM3MetalDecode.proposalDepth(offset: 255), 15)
        XCTAssertEqual(LFM3MetalDecode.proposalDepth(offset: 1022), 1)
        XCTAssertEqual(LFM3MetalDecode.proposalDepth(offset: 1023), 0)
        XCTAssertEqual(LFM3MetalDecode.proposalDepth(offset: 1024), 15)
        XCTAssertEqual(LFM3MetalDecode.proposalDepth(offset: 1151), 0)
        let proposal = DFlash2TreeProposal(
            tokens: [597, 16, 5205, 124, 302, 276, 444, 591, 18, 818, 478, 1234, 156, 42, 16, 454],
            parents: [-1, 0, 0, 1, 2, 4, 4, 6, 6, 7, 9, 9, 9, 12, 12, 14], logProbabilities: Array(repeating: 0, count: 16)
        )
        let sequence = Array(repeating: Self.code, count: 360).flatMap { $0 }
        // Include the first sliding-window eviction and both sides of
        // attention block boundaries. The path has gaps from sibling rows.
        for length in [19, 251, 313, 1022, 1024, 1108, 1151, 1152, 4091, 4096, 8189, 8192] {
            let prompt = Array(sequence.prefix(length))
            let history = model.target.makeHistory(reservation: length + 48)
            for offset in stride(from: 0, to: length, by: 512) {
                let ids = Array(prompt[offset..<min(offset + 512, length)])
                _ = model.target.forward(model.target.embedding[MLXArray(ids)],
                    layout: .init(offset: offset, count: ids.count, tree: nil), history: history, capture: false)
                history.forEach { $0.commit() }
                MLX.eval(history.compactMap(\.past))
            }
            func decoder() throws -> LFM3MetalDecode {
                try LFM3MetalDecode(weights, history: history, draftHistory: [], prompt: length, config: config, width: 1)
            }
            let limit = LFM3MetalDecode.proposalDepth(offset: length)
            let count = LFM3Tree(proposal).depths.prefix(while: { $0 <= limit }).count
            let tree = LFM3Tree(proposal.prefix(nodes: count - 1))
            let serial = try decoder(), forked = try decoder()
            _ = try forked.verify(tree, offset: length, history: prompt[...])
            var stream = prompt
            for row in try XCTUnwrap(tree.paths.last) {
                let id = tree.tokens[row]
                _ = try serial.step(anchor: id, offset: stream.count, budget: 0, history: stream[...], committed: row == 0 ? [] : [0])
                let width = LFM3Variant.vocabulary
                let actual = forked.logits.skipping(bytes: row * width * 4).read(UInt32.self, count: width)
                let expected = serial.logits.read(UInt32.self, count: width)
                XCTAssertTrue(actual.elementsEqual(expected), "logits differ at \(length) tokens, branch row \(row)")
                stream.append(id)
            }
        }
    }

    func testNativeHeadAndCommittedForkMatchSerialPath() throws {
        guard LFM3MetalQ4.supported else { throw XCTSkip("Requires Apple family 10 Metal") }
        let model = try LFM3Model(root: root(), variant: .text, enableDraft: true)
        let weights = try XCTUnwrap(model.native), draft = try XCTUnwrap(model.draft)
        let prompt = Array(repeating: Self.code, count: 12).flatMap { $0 }
        let history = model.target.makeHistory()
        let context = draft.layers.map { _ in LFM3History() }
        let pass = model.target.forward(model.target.embedding[MLXArray(prompt)],
            layout: .init(offset: 0, count: prompt.count, tree: nil), history: history, capture: true)
        history.forEach { $0.commit() }
        draft.append(try XCTUnwrap(pass.features), offset: 0, history: context)
        MLX.eval((history + context).compactMap(\.past))
        let config = GenerationConfig(maxTokens: 32, temperature: 0, repetitionPenalty: nil)
        let decoder = try LFM3MetalDecode(weights, history: history, draftHistory: context, prompt: prompt.count,
                                           config: config, width: 1)
        let tree = LFM3Tree(.init(tokens: [597, 16, 5205, 124, 302], parents: [-1, 0, 0, 1, 2],
                                   logProbabilities: [0, -1, -2, -3, -4]))
        _ = try decoder.verify(tree, offset: prompt.count, history: prompt[...])
        let count = tree.tokens.count * LFM3Variant.vocabulary
        let packed = decoder.logits.read(Float.self, count: count)
        try weights.gpu.submit { pass in
            pass.call("tied_head", [decoder.normalized, weights.embedding, decoder.logits], [128_000], groups: 4000)
        }
        let plain = decoder.logits.read(Float.self, count: count)
        XCTAssertTrue(packed.elementsEqual(plain), "the output projection must use the same half weights as the embedding")

        let branch = [0, 2, 4]
        let sequence = branch.map { tree.tokens[$0] } + [3980]
        let baseline = model.target.forward(model.target.embedding[MLXArray(sequence)],
            layout: .init(offset: prompt.count, count: sequence.count, tree: nil), history: history, capture: false)
        let expected = argMax(model.target.logits(baseline.hidden[(-1)..., 0...])).item(Int.self)
        let (_, choices) = try decoder.step(anchor: 3980, offset: prompt.count + 3, budget: 3,
            history: (prompt + sequence.dropLast())[...], committed: branch)
        var sampler = LFM3Sampler(config: config, seed: 1)
        XCTAssertEqual(try sampler.choose(choices, row: 0), expected)
    }
    #endif

    func testTargetPrefillAndTreeAgainstSinglePath() throws {
        let url = try root()
        let target = try LFM3Target(weights: .init(url: url.appending(path: "target/\(LFM3Variant.text.targetFile)"),
                                                   kind: .target, variant: .text))
        let cache = target.makeHistory()
        let prompt = Self.prompt
        let prefill = target.forward(target.embedding[MLXArray(prompt)],
            layout: .init(offset: 0, count: prompt.count, tree: nil), history: cache, capture: false)
        let logits = target.logits(prefill.hidden[(-1)..., 0...])
        for layer in cache { layer.commit() }
        let first = argMax(logits).item(Int.self)
        XCTAssertTrue([597, 41176].contains(first), "unexpected first token \(first)")
        let tree = LFM3Tree(.init(tokens: [first, 16, 5205, 124, 302], parents: [-1, 0, 0, 1, 2],
                                  logProbabilities: [0, -1, -2, -3, -4]))
        let verified = target.forward(target.embedding[MLXArray(tree.tokens)],
            layout: .init(offset: prompt.count, count: 5, tree: tree), history: cache, capture: true)
        let branch = [0, 2, 4]
        let expected = target.forward(target.embedding[MLXArray(branch.map { tree.tokens[$0] })],
            layout: .init(offset: prompt.count, count: 3, tree: nil), history: cache, capture: true)
        let error = abs(verified.hidden[MLXArray(branch)] - expected.hidden).mean().item(Float.self)
        XCTAssertLessThan(error, 0.05)
        let actual = argMax(target.logits(verified.hidden[MLXArray(branch)]), axis: -1)
        XCTAssertEqual(actual.asArray(Int.self), argMax(target.logits(expected.hidden), axis: -1).asArray(Int.self))
    }
}
