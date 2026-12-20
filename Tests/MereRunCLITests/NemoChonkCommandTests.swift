import XCTest
@testable import MereRunCLI
@testable import MereRunCore

final class NemoChonkCommandTests: XCTestCase {
    func testNativeEngineAndChatFlags() throws {
        let id = NemoChonkResources.modelID
        let command = try TextChat.parse(["--model", id, "--prompt", "Hello", "--reasoning-effort", "0.5", "--seed", "5"])
        XCTAssertEqual(command.normalizedModelIdentifier, id)
        let serve = try APIServe.parse(["--engine", "text-chat-nemochonk"])
        XCTAssertEqual(serve.engine.runtimeServingEngine, .textChatNemoChonk)
        XCTAssertEqual(serve.defaultRuntimeModelID(modelPath: nil), id)
        XCTAssertTrue(CodeGenServer.usesOpenAIChannels(engine: .textChatNemoChonk, modelID: id))
        let profile = try XCTUnwrap(ManagedModelCatalog.apiProfile(for: id))
        let capabilities = APIEngineCapabilities.catalog(profile)
        XCTAssertTrue(capabilities.usesNativeToolHistory)
        XCTAssertTrue(capabilities.supportsVisionContentParts)
        XCTAssertTrue(capabilities.supportsReasoningEffort)
        XCTAssertFalse(capabilities.supportsStructuredOutputs)
    }

    func testAPIKeepsImageOrderAndMapsReasoning() throws {
        let id = NemoChonkResources.modelID
        let json = """
        {"model":"\(id)", "reasoning_effort":"max", "chat_template_kwargs":{"enable_thinking":true}, "messages":[{"role":"user","content":[
            {"type":"image_url","image_url":{"url":"file:///one.png"}},
            {"type":"text","text":"Compare with"},
            {"type":"image_url","image_url":{"url":"file:///two.png"}}
        ]}]}
        """
        let wire = try JSONDecoder().decode(OpenAIChatRequest.self, from: Data(json.utf8))
        let profile = try XCTUnwrap(ManagedModelCatalog.apiProfile(for: id))
        let request = try APIServerContract.chatRequest(
            from: wire, fallbackLoraPath: nil, contextSize: 8192,
            capabilities: .catalog(profile), servedModelID: id, apiProfile: profile)
        XCTAssertTrue(request.showThinking)
        XCTAssertEqual(request.reasoningEffort, 1)
        XCTAssertEqual(request.minP, 0.005)
        XCTAssertEqual(request.messages.first?.contentBlocks, [
            .image(reference: "file:///one.png", identity: "file:///one.png"),
            .text("Compare with"),
            .image(reference: "file:///two.png", identity: "file:///two.png")
        ])
    }
}
