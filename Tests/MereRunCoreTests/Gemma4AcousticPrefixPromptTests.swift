import Foundation
import MLX
import XCTest
@testable import MereRunCore

final class Gemma4AcousticPrefixPromptTests: XCTestCase {
    func testExpandedPromptTokensMatchesGemma4Framing() throws {
        let boa = 256_000
        let audio = 258_881
        let eoa = 258_883
        let tokens = [2, 105, 2364, 107, 999, audio, 106]

        let expanded = try Gemma4AcousticPrefixPrompt.expandedPromptTokens(
            tokens,
            softTokenCounts: [4],
            audioTokenId: audio,
            boaTokenId: boa,
            eoaTokenId: eoa
        )
        XCTAssertEqual(expanded, [2, 105, 2364, 107, 999, boa, audio, audio, audio, audio, eoa, 106])

        let types = Gemma4AcousticPrefixPrompt.mmTokenTypeIds(tokens: expanded, audioTokenId: audio)
        MLX.eval(types)
        XCTAssertEqual(types.shape, [1, expanded.count])
        XCTAssertEqual(types.asArray(Int32.self), [0, 0, 0, 0, 0, 0, 3, 3, 3, 3, 0, 0])
    }

    func testExpandedPromptTokensRejectsClipCountMismatch() {
        XCTAssertThrowsError(
            try Gemma4AcousticPrefixPrompt.expandedPromptTokens(
                [2, 258_881, 106],
                softTokenCounts: [32, 32],
                audioTokenId: 258_881,
                boaTokenId: 256_000,
                eoaTokenId: 258_883
            )
        )
    }

    func testConcatenatedSoftTokensRoundTrip() throws {
        let clipA = ChatAudioSoftTokenClip(tokenCount: 2, hiddenSize: 3, float32Values: [1, 2, 3, 4, 5, 6])
        let clipB = ChatAudioSoftTokenClip(tokenCount: 1, hiddenSize: 3, float32Values: [7, 8, 9])
        let tensor = try Gemma4AcousticPrefixPrompt.concatenatedSoftTokens([clipA, clipB])
        MLX.eval(tensor)
        XCTAssertEqual(tensor.shape, [1, 3, 3])
        XCTAssertEqual(tensor.asArray(Float.self), [1, 2, 3, 4, 5, 6, 7, 8, 9])
    }
}
