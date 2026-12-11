import Foundation
import MereRunMLXTestSupport
@testable import MereRunMusic
import MereRunQwenModel
import MLX
import XCTest

final class ACEMusicTests: MLXTestCase {
    func testPromptAndPlanUseTheUpstreamBoundaries() throws {
        let request = try ACEMusicRequest(caption: "  Soft jazz  ", lyrics: "[Intro]", duration: 20)
        XCTAssertEqual(request.chat, """
            <|im_start|>system
            # Instruction
            Generate audio semantic tokens based on the given conditions:<|im_end|>
            <|im_start|>user
            # Caption
            Soft jazz

            # Lyric
            [Instrumental]


            # Reference
            none
            use_abc: false<|im_end|>
            <|im_start|>assistant

            """)
        let plan = try XCTUnwrap(ACEMusicPlan(
            generated: "<think>\nbpm: 90\nduration: 45\nkeyscale: E minor\n</think>", request: request
        ))
        XCTAssertEqual(plan.duration, 20)
        XCTAssertEqual(plan.text, "<think>\nbpm: 90\nduration: 20\nkeyscale: E minor\n</think>")
        XCTAssertTrue(plan.rendererPrompts().caption.contains("- duration: 20 seconds\n<|endoftext|>\n"))
        XCTAssertEqual(plan.rendererPrompts().lyrics, "# Languages\nzxx\n\n# Lyric\n[Intro]<|endoftext|>\n")
        XCTAssertNil(ACEMusicPlan(generated: "<think>\nduration: 10\n", request: request))
    }

    func testReleasedLanguageModelKeysMatchNativeParameterNames() throws {
        let tensor = MLXArray.zeros([1, 1], dtype: .bfloat16)
        let checkpoint = [
            "model.language_model.embed_tokens.weight": tensor,
            "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": tensor,
            "model.language_model.norm.weight": tensor,
        ]
        let parameters = try ACEMusicLanguageModel.nativeWeights(from: checkpoint)
        XCTAssertEqual(Set(parameters.keys), [
            "model.embed_tokens.weight", "model.layers.0.linear_attn.in_proj_qkv.weight", "model.norm.weight",
        ])
        XCTAssertThrowsError(try ACEMusicLanguageModel.nativeWeights(from: ["model.vision.encoder.weight": tensor]))
    }

    func testCoreVisitsAndOrthogonalWrite() {
        XCTAssertEqual(Q35ACEMusicLoop.visits(depth: 2),
                       Array(0..<16) + Array(8..<16) + Array(16..<24))
        let adjusted = Q35ACEMusicLoop.inject(
            MLXArray([6.0 as Float, 4.0]), write: MLXArray([2.0 as Float, 0.0]),
            decay: MLXArray(0.5 as Float), epsilon: 1e-6
        ).asArray(Float.self)
        XCTAssertEqual(adjusted[0], 2, accuracy: 2e-6)
        XCTAssertEqual(adjusted[1], 2, accuracy: 2e-6)
    }

    func testVariableStepCoefficientsIntegrateQuadraticExactly() {
        let nodes: [Float] = [0.6, 0.9, 1.0]
        let coefficients = ACEMusicSolver.weights(nodes, start: 0.6, end: 0.25)
        XCTAssertEqual(coefficients.reduce(0, +), 1, accuracy: 1e-5)
        let result = zip(coefficients, nodes).reduce(Float(0)) { sum, term in sum + term.0 * term.1 * term.1 }
        XCTAssertEqual(result, (pow(0.6, 3) - pow(0.25, 3)) / (3 * (0.6 - 0.25)), accuracy: 1e-5)
    }

    func testWindowAndDecoderChunkOwnershipAtBoundaries() {
        XCTAssertEqual(ACEMusicGeneration.windows(frames: 768), [0..<768])
        XCTAssertEqual(ACEMusicGeneration.windows(frames: 769), [0..<768, 512..<769])
        XCTAssertEqual(ACEMusicGeneration.windows(frames: 1281), [0..<768, 512..<1280, 1024..<1281])
        XCTAssertEqual(ACEMusicDecoder.chunks(frames: 225, size: 128, overlap: 32), [
            .init(frames: 0..<128, stableEnd: 112), .init(frames: 96..<224, stableEnd: 208),
            .init(frames: 97..<225, stableEnd: 225),
        ])
        var song: [Float] = [1, 2, 3, 4, 5, 6]
        ACEMusicGeneration.merge([10, 11, 12, 13, 14, 15], into: &song, start: 2)
        XCTAssertEqual(song, [1, 2, 3, 4, 12, 13, 14, 15])
    }

    func testCenteredOverlapAddPreservesStereoAndNormalizesTheWindow() {
        let window = RoFormerDSP.periodicHannWindow(length: 8)
        let mono = tiled(window, repetitions: [4]).reshaped(1, 4, 8)
        let frames = concatenated([mono, -mono * 0.5], axis: 0)
        let output = ACEMusicDecoder.overlapAdd(frames, window: window, hop: 2, length: 8)
        XCTAssertEqual(output.shape, [2, 8])
        for value in output[0].asArray(Float.self) { XCTAssertEqual(value, 1, accuracy: 1e-6) }
        for value in output[1].asArray(Float.self) { XCTAssertEqual(value, -0.5, accuracy: 1e-6) }
    }
}

extension ACEMusicTests {
    func testABCMeasureBoundariesIgnoreCommentsAndChordBars() throws {
        let source = """
            X:1
            M:6/8
            Q:3/8=80
            K:Bbm
            "B|b"B2 c2 d2 | d e f % comment |
            """
        let complete = try ACEMusicScore.validate(source)
        XCTAssertTrue(complete.hasSuffix("\"B|b\"B2 c2 d2 |"))
        XCTAssertEqual(ACEMusicScore.metadata(complete), [
            "bpm": "120.0", "timesignature": "6", "keyscale": "B♭ minor",
        ])
        XCTAssertThrowsError(try ACEMusicScore.validate("K:C\n\"quoted | only\" C % |"))
    }

    func testExpandedRequestAndSessionRoundTrip() throws {
        var options = ACEMusicOptions()
        options.draftTokens = 4
        options.draftTextTokens = 7
        options.steps = 7
        options.solver = .euler
        options.guidance = 2.5
        options.score = "X:1\nK:C\nC4 |"
        let request = try ACEMusicRequest(caption: "Piano", duration: 6, seed: 43, options: options)
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: directory) }
        let session = try ACEMusicSession.create(directory: directory, request: request)
        session.state.plan = "<think>\nduration: 6\n</think>"
        session.state.score = request.options.score
        session.state.codes = [0, 13, 32767]
        session.state.randomKey = [42, 43]
        try session.commit()
        let restored = try ACEMusicSession.open(directory: directory)
        XCTAssertEqual(restored.request, request)
        XCTAssertEqual(restored.state.codes, [0, 13, 32767])
        XCTAssertEqual(restored.state.randomKey, [42, 43])
        XCTAssertEqual(restored.score, request.options.score)
        XCTAssertTrue(request.chat.contains("use_abc: true"))
    }

    func testStreamingOnlyPublishesStableFrames() {
        var timeline = ACEMusicTimeline()
        let one = ACEMusicTimeline.samplesPerFrame
        var emitted: [Float] = []
        timeline.accept(frames: 0..<3, latent: .zeros([3, 128]), pcm: Array(repeating: 1, count: 3 * one))
        timeline.emit(through: 1) { emitted += $0 }
        timeline.accept(frames: 1..<4, latent: .zeros([3, 128]), pcm: Array(repeating: 4, count: 3 * one))
        timeline.emit(through: 2) { emitted += $0 }
        timeline.emit(through: 4) { emitted += $0 }
        XCTAssertEqual(emitted.count, 4 * one)
        XCTAssertEqual(emitted, timeline.samples)
        XCTAssertEqual(emitted[0], 1)
        XCTAssertEqual(emitted.last, 4)
    }

    func testEulerUsesRequestedIntervals() throws {
        var evaluations = 0
        let output = try ACEMusicSolver.integrate(MLXArray(1.0), shift: 1, kind: .euler, steps: 4) { _, _, _, _ in
            evaluations += 1
            return MLXArray(0.25)
        }
        XCTAssertEqual(evaluations, 4)
        XCTAssertEqual(output.item(Float.self), 0.75, accuracy: 1e-6)
    }
}
