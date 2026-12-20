import Foundation
import MereRunContract
import XCTest
@testable import MereRunCore

final class ChatExecutionTests: XCTestCase {
    func testQwenPiAdapterUsesItsPublishedSamplingDefaults() throws {
        let spec = try XCTUnwrap(ManagedAdapterCatalog.spec(for: ManagedAdapterCatalog.qwen38PiID))
        let request = ChatRequest(
            messages: [.init(role: .user, content: "hello")],
            lora: .local(path: spec.installedFileURL().path, scale: 1)
        )
        let defaults = try ChatRequestResolver.resolve(request, modelID: spec.baseModelID, sampling: .init(), policy: .openAI)
        XCTAssertFalse(defaults.showThinking)
        XCTAssertEqual(defaults.temperature, 0.8)
        XCTAssertEqual(defaults.topP, 1)
        XCTAssertNil(defaults.topK)
        let overrides = try ChatRequestResolver.resolve(
            request, modelID: spec.baseModelID, sampling: .init(temperature: 0, thinking: true), policy: .command
        )
        XCTAssertTrue(overrides.showThinking)
        XCTAssertEqual(overrides.temperature, 0)
    }

    func testTokenBudgetValidationMatchesShellContract() {
        for (tokens, context) in [(0, 128), (-1, 128), (129, 128), (128, 0), (128, -1), (128, 128), (1, 1)] {
            let issue = TextChatTokenBudget.issue(maxTokens: tokens, contextSize: context)
            let request = ChatRequest(messages: [.init(role: .user, content: "Question")],
                                      maxTokens: tokens, maxContextTokens: context)
            if let issue {
                XCTAssertThrowsError(try ChatRequestResolver.validate(request)) { error in
                    XCTAssertEqual(error as? ChatRequestIssue, ChatRequestIssue(issue.field, issue.message))
                }
            } else {
                XCTAssertNoThrow(try ChatRequestResolver.validate(request))
            }
        }
    }

    func testCompatibilityDefaultsKeepCommandAndOpenAIBehavior() throws {
        let request = ChatRequest(messages: [.init(role: .user, content: "hello")])
        let fixtures: [(String, Double, Double, Int?, Double)] = [
            ("fixture", 0.7, 0.9, nil, 0),
            (LFM2Resources.visionModelId, 0.2, 0.9, 50, 0),
            (LFM2Resources.visionBF16ModelId, 0, 0.9, 50, 0),
            (LagunaResources.modelID, 1, 1, 20, 0.02),
            (MuseGlimmerResources.modelId, 1, 0.95, 64, 0),
            (NemotronHResources.modelID, 1, 0.95, nil, 0),
            (NemotronOmniResources.modelID, 0.6, 0.95, nil, 0)
        ]
        for (id, temperature, topP, topK, minP) in fixtures {
            let command = try ChatRequestResolver.resolve(request, modelID: id, sampling: .init(), policy: .command)
            XCTAssertEqual(command.temperature, temperature, id)
            XCTAssertEqual(command.topP, topP, id)
            XCTAssertEqual(command.topK, topK, id)
            XCTAssertEqual(command.minP, minP, id)
        }
        let api = try ChatRequestResolver.resolve(request, modelID: "fixture", sampling: .init(), policy: .openAI)
        XCTAssertEqual(api.temperature, 1)
        XCTAssertEqual(api.topP, 0.95)
        let muse = try ChatRequestResolver.resolve(request, modelID: MuseGlimmerResources.modelId, sampling: .init(), policy: .openAI)
        XCTAssertNil(muse.topK, "The v1 API keeps its existing omitted top-k behavior")
    }

    func testRuntimePreservesGeneratorIdentityAndStandaloneSelection() {
        let generator = Flux2KleinGenerator()
        for standalone in [true, false] {
            let runtime = NativeChatRuntime.textChatKlein(generator, modelPath: "/fixture", useStandalone: standalone)
            XCTAssertEqual(Mirror(reflecting: runtime).displayStyle, .struct)
            XCTAssertTrue(runtime.generator(as: Flux2KleinGenerator.self) === generator)
            XCTAssertNil(runtime.generator(as: Gemma4Generator.self))
            XCTAssertEqual(runtime.modelPath, "/fixture")
            XCTAssertEqual(runtime.useStandalone, standalone)
        }
    }

    func testAdditionalAdapterNeedsNoNewPublicRuntimeCase() async throws {
        struct NewGenerator: Sendable {}
        struct NewAdapter: NativeChatRuntimeAdapter {
            let generator = NewGenerator()
            let modelPath: String? = nil
            func prepare(progressHandler: (@Sendable (ChatProgress) -> Void)?) async throws {}
            func unload() async {}
            func generate(
                _ request: ChatRequest, progressHandler: (@Sendable (ChatProgress) -> Void)?
            ) async throws -> ChatResponse {
                ChatResponse(response: "new runtime", tokensGenerated: 2)
            }
        }

        let runtime = NativeChatRuntime(adapter: NewAdapter())
        XCTAssertNotNil(runtime.generator(as: NewGenerator.self))
        XCTAssertNil(runtime.modelPath)
        XCTAssertFalse(runtime.useStandalone)
        let request = ChatRequest(messages: [.init(role: .user, content: "hello")])
        let output = try await runtime.chat(request, progressHandler: nil)
        XCTAssertEqual(output.response, "new runtime")
    }

    func testCommandSelectionPreservesFamiliesAndModelPaths() throws {
        let path = "/fixture/model"
        func check<Generator: Sendable>(_ id: String, _ type: Generator.Type) throws {
            let runtime = try NativeChatRuntime.command(modelID: id, modelPath: path)
            XCTAssertNotNil(runtime.generator(as: type), id)
            XCTAssertEqual(runtime.modelPath, path, id)
        }
        try check(Psi3ChatResources.defaultModelId, Psi3ChatGenerator.self)
        try check(InklingResources.modelID, InklingGenerator.self)
        try check(DiffusionGemmaResources.modelID, DiffusionGemmaGenerator.self)
        try check(Gemma4Resources.defaultModelId, Gemma4Generator.self)
        try check(LagunaResources.modelID, LagunaGenerator.self)
        try check(Q35Resources.ornith35BMLX4BitModelId, Q35Generator.self)
        try check(LFM2Resources.visionModelId, LFM2Generator.self)
        XCTAssertThrowsError(try NativeChatRuntime.command(modelID: LagunaResources.modelID, modelPath: nil))
    }

    func testBF16LFM25VisionUsesNativeRuntime() throws {
        let runtime = try NativeChatRuntime.command(
            modelID: LFM2Resources.visionBF16ModelId,
            modelPath: "/fixture/vision"
        )
        guard runtime.generator(as: LFM2Generator.self) != nil else {
            return XCTFail("BF16 LFM2.5 vision must use the native LFM2 runtime")
        }
        XCTAssertEqual(runtime.modelPath, "/fixture/vision")
    }

    func testEmptyModelSelectionKeepsTheSelectedEngineDefault() async throws {
        // Gemma4 claims an empty spec, so the substituted ID has to stay in its family.
        let runtime = try NativeChatRuntime.command(modelID: "", modelPath: nil)
        guard let generator = runtime.generator(as: Gemma4Generator.self) else {
            return XCTFail("An empty model spec should keep selecting the Gemma4 family")
        }
        let modelID = await generator.modelId
        XCTAssertEqual(modelID, Gemma4Resources.defaultModelId)
    }

    func testExplicitOptionsPreserveToolMediaAndDiagnosticRequests() throws {
        let request = ChatRequest(
            messages: [.init(role: .user, content: "inspect", imageUrl: "/image.png", audioUrl: "/audio.wav")],
            maxTokens: 19, presencePenalty: 0.3, frequencyPenalty: -0.2, repetitionPenalty: 1.1,
            seed: 42, reasoningEffort: 0.4, lora: .local(path: "/adapter", scale: 0.7), requiresJSON: true,
            tools: [.init(name: "lookup", description: "Look up a value", parameters: [:])],
            toolChoice: .required, parallelToolCalls: true, stopSequences: ["STOP"],
            kvCacheMode: .affine8, maxContextTokens: 32, logprobCapture: .top(3), showUnmasking: true
        )
        var expected = request
        expected.temperature = 0
        expected.topP = 1
        expected.topK = 0
        expected.minP = 0.1
        expected.showThinking = false
        for policy in [ChatDefaultPolicy.command, .openAI] {
            let effective = try ChatRequestResolver.resolve(
                request, modelID: LagunaResources.modelID,
                sampling: .init(temperature: 0, topP: 1, topK: 0, minP: 0.1, thinking: true), policy: policy
            )
            XCTAssertEqual(effective, expected)
        }
    }

    func testInvalidRequestsNeverReachAnExecutor() async throws {
        let valid = ChatRequest(messages: [.init(role: .user, content: "hello")], maxTokens: 10, maxContextTokens: 20)
        let invalid: [(String, (inout ChatRequest) -> Void)] = [
            ("messages", { $0.messages = [] }), ("max_tokens", { $0.maxTokens = 0 }),
            ("max_tokens", { $0.maxTokens = 21 }), ("context_size", { $0.maxContextTokens = 0 }),
            ("temperature", { $0.temperature = .nan }), ("top_p", { $0.topP = 1.1 }),
            ("top_k", { $0.topK = -1 }), ("min_p", { $0.minP = .infinity }),
            ("presence_penalty", { $0.presencePenalty = 3 }),
            ("repetition_penalty", { $0.repetitionPenalty = .greatestFiniteMagnitude })
        ]
        for (field, change) in invalid {
            var request = valid
            change(&request)
            do {
                _ = try await ChatGenerationOperation.run(request) {
                    XCTFail("Invalid request reached generation")
                    return ChatResponse(response: "unexpected", tokensGenerated: 1)
                }
                XCTFail("Invalid request succeeded")
            } catch let issue as ChatRequestIssue {
                XCTAssertEqual(issue.field, field)
            }
        }
    }

    func testConversationRetainsRuntimeUntilAllResponsesAndAwaitsCleanup() async throws {
        let trace = ChatExecutionTrace()
        let request = ChatRequest(messages: [.init(role: .user, content: "hello")])
        let response = ChatResponse(response: "done", tokensGenerated: 2, toolCalls: [.init(name: "lookup", arguments: [:])])
        let result = try await ChatGenerationOperation.withCleanup {
            for turn in 1...2 {
                let actual = try await ChatGenerationOperation.run(request) {
                    await trace.append("turn-\(turn)")
                    return response
                }
                XCTAssertEqual(actual, response)
            }
            return response
        } cleanup: {
            await trace.append("released")
        }
        XCTAssertEqual(result, response)
        let events = await trace.events
        XCTAssertEqual(events, ["turn-1", "turn-2", "released"])
    }

    func testFailureAndCancellationBeforeOrAfterGenerationAwaitCleanup() async throws {
        for mode in 0...2 {
            let trace = ChatExecutionTrace()
            let task = Task {
                try await ChatGenerationOperation.withCleanup {
                    if mode == 0 { withUnsafeCurrentTask { $0?.cancel() } }
                    return try await ChatGenerationOperation.run(.init(messages: [.init(role: .user, content: "hello")])) {
                        await trace.append("generated")
                        if mode == 1 { throw ChatRequestIssue("fixture", "failed") }
                        withUnsafeCurrentTask { $0?.cancel() }
                        return ChatResponse(response: "must not succeed", tokensGenerated: 1)
                    }
                } cleanup: {
                    await trace.append("released")
                }
            }
            do {
                _ = try await task.value
                XCTFail("Interrupted operation succeeded")
            } catch {
                XCTAssertTrue(mode == 1 ? error is ChatRequestIssue : error is CancellationError)
            }
            let events = await trace.events
            XCTAssertEqual(events, mode == 0 ? ["released"] : ["generated", "released"])
        }
    }
}

private actor ChatExecutionTrace {
    var events: [String] = []
    func append(_ event: String) { events.append(event) }
}
