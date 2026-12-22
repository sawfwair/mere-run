import Foundation
import XCTest
@testable import MereRunCLI
@testable import MereRunCore

final class RawCompletionContractTests: XCTestCase {
    private let model = Inkling2Resources.miniBaseModelID

    private func resolve(_ completion: OpenAICompletionRequest, servedModelID: String? = nil) throws -> ChatRequest {
        let served = servedModelID ?? model
        let profile = try XCTUnwrap(ManagedModelCatalog.apiProfile(for: served))
        return try APIServerContract.chatRequest(
            from: APIServerContract.chatRequest(fromCompletion: completion), fallbackLoraPath: nil, contextSize: 8192,
            capabilities: .catalog(profile), servedModelID: served)
    }

    func testCompletionRunsAsOneRawPromptWithBranchingOptions() throws {
        let payload = """
        {"model":"\(model)","prompt":"Once upon a","max_tokens":32,"n":4,"logprobs":5,"stream":true,"seed":9,
         "mere_stop_mode":"fork","mere_fork_entropy":3.5,"mere_loop_passes":2,"mere_pass_logprobs":4}
        """
        let completion = try JSONDecoder().decode(OpenAICompletionRequest.self, from: Data(payload.utf8))
        let request = try resolve(completion)
        XCTAssertEqual(request.messages.map(\.content), ["Once upon a"])
        XCTAssertEqual(request.maxTokens, 32)
        XCTAssertEqual(request.seed, 9)
        XCTAssertEqual(request.logprobCapture, .top(5))
        XCTAssertEqual(request.rawCompletion, RawCompletionOptions(
            choices: 4, stopMode: .fork, forkEntropy: 3.5, loopPasses: 2, passTopLogprobs: 4, streamTokens: true))
    }

    func testZeroLogprobsReportsOnlyTheChosenToken() throws {
        let request = try resolve(OpenAICompletionRequest(model: model, prompt: "A", logprobs: 0))
        XCTAssertEqual(request.logprobCapture, .tokens)
        XCTAssertEqual(try resolve(OpenAICompletionRequest(model: model, prompt: "A")).logprobCapture, .none)
    }

    func testRejectsUnsupportedFieldsAndOutOfRangeOptions() throws {
        let invalid: [(String, OpenAICompletionRequest)] = {
            var echo = OpenAICompletionRequest(model: model, prompt: "A"); echo.echo = true
            var suffix = OpenAICompletionRequest(model: model, prompt: "A"); suffix.suffix = "B"
            var bestOf = OpenAICompletionRequest(model: model, prompt: "A", n: 2); bestOf.best_of = 3
            return [
                ("prompt", OpenAICompletionRequest(model: model, prompt: "")),
                ("echo", echo), ("suffix", suffix), ("best_of", bestOf),
                ("logprobs", OpenAICompletionRequest(model: model, prompt: "A", logprobs: 21)),
                ("n", OpenAICompletionRequest(model: model, prompt: "A", n: 9)),
                ("loop_passes", OpenAICompletionRequest(model: model, prompt: "A", mere_loop_passes: 4)),
                ("pass_logprobs", OpenAICompletionRequest(model: model, prompt: "A", mere_pass_logprobs: 21)),
                ("fork_entropy", OpenAICompletionRequest(model: model, prompt: "A", mere_fork_entropy: 0)),
            ]
        }()
        for (field, completion) in invalid {
            XCTAssertThrowsError(try resolve(completion), field) { error in
                guard case APIRequestValidationError.invalidField(let name, _) = error else {
                    return XCTFail("\(field): \(error)")
                }
                XCTAssertEqual(name, field)
            }
        }
    }

    func testChatModelsRejectRawCompletions() throws {
        XCTAssertThrowsError(try resolve(OpenAICompletionRequest(model: Inkling2Resources.modelID, prompt: "A"),
                                         servedModelID: Inkling2Resources.modelID))
    }

    func testChatRouteStillRejectsStreamedLogprobsAndBranches() throws {
        let profile = try XCTUnwrap(ManagedModelCatalog.apiProfile(for: model))
        let user = OpenAIChatMessage(role: "user", content: "A")
        for chat in [OpenAIChatRequest(model: model, messages: [user], stream: true, logprobs: true),
                     OpenAIChatRequest(model: model, messages: [user], n: 2)] {
            XCTAssertThrowsError(try APIServerContract.chatRequest(
                from: chat, fallbackLoraPath: nil, contextSize: 8192, capabilities: .catalog(profile), servedModelID: model))
        }
    }

    func testResponseCarriesEveryChoiceWithLegacyAndDetailedLogprobs() throws {
        let alternative = ChatTopLogprob(tokenID: 7, token: " cat", rawLogprob: -1.5, policyLogprob: -1.5)
        let measured = ChatTokenLogprob(tokenID: 5, token: " dog", region: .visible, rawLogprob: -0.5, policyLogprob: -0.4,
                                        rawEntropy: 1.2, policyEntropy: 1.1, rawTop1Top2Margin: 1,
                                        policyTop1Top2Margin: 1, topLogprobs: [alternative])
        let passes = [RawCompletionPassLogprobs(pass: 1, logprob: -0.9, entropy: 2, topLogprobs: [alternative])]
        let tokens = [RawCompletionToken(choice: 1, tokenID: 5, text: " dog", logprob: measured, passes: passes),
                      RawCompletionToken(choice: 1, tokenID: 6, text: ".", logprob: measured)]
        var result = ChatResponse(response: "", tokensGenerated: 3, promptTokens: 4)
        result.rawCompletionChoices = [
            RawCompletionChoice(index: 0, text: " a", finishReason: .length, tokens: []),
            RawCompletionChoice(index: 1, text: " dog.", finishReason: .stopSequence, matchedStopSequence: "\n", tokens: tokens),
        ]
        let response = APIServerContract.completionResponse(result, modelID: model, logprobs: true)
        XCTAssertEqual(response.object, "text_completion")
        XCTAssertEqual(response.choices.map(\.text), [" a", " dog."])
        XCTAssertEqual(response.choices.map(\.finish_reason), ["length", "stop"])
        XCTAssertEqual(response.usage?.total_tokens, 7)
        let logprobs = try XCTUnwrap(response.choices[1].logprobs)
        XCTAssertEqual(logprobs.tokens, [" dog", " dog"])
        XCTAssertEqual(logprobs.text_offset, [0, 4])
        XCTAssertEqual(logprobs.top_logprobs.first, [" cat": -1.5])
        XCTAssertEqual(logprobs.mere_tokens.map(\.text), [" dog", "."])
        XCTAssertEqual(logprobs.mere_tokens.first?.passes?.first?.top_logprobs.first?.token, " cat")
        XCTAssertNil(logprobs.mere_tokens.last?.passes)
        XCTAssertNoThrow(try JSONEncoder().encode(response))
    }
}
