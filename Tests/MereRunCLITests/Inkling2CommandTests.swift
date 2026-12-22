import Foundation
import XCTest
@testable import MereRunCLI
@testable import MereRunCore

final class Inkling2CommandTests: XCTestCase {
    func testLocalCheckpointPathPreservesCaseAndResolvesNativeFamily() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("Inkling2-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let image = root.appendingPathComponent("image.png")
        try Data().write(to: image)
        for type in ["inkling2", "inkling2_loop"] {
            try Data(#"{"model_type":"\#(type)"}"#.utf8).write(to: root.appendingPathComponent("config.json"))
            let command = try TextChat.parse(["--model", root.path, "--prompt", "hello", "--image", image.path, "--reasoning-effort", "0.2"])
            XCTAssertEqual(command.normalizedModelIdentifier, root.path)
            XCTAssertEqual(NativeChatRuntime.commandFamily(modelID: root.path), type == "inkling2_loop" ? .inkling2Mini : .inkling2)
            XCTAssertTrue(command.makePreflightReport(modelID: root.path, installedModelPath: root.path).diagnostics.isEmpty)
            let server = try APIServe.parse(["--engine", "text-chat-inkling2", "--model", root.path])
            XCTAssertEqual(server.engine.runtimeServingEngine, .textChatInkling2)
            XCTAssertEqual(try server.resolveModelPath(), root.path)
        }
    }

    func testBaseAcceptsRawPromptsAndRejectsChatControls() throws {
        let model = Inkling2Resources.miniBaseModelID
        let args = ["mere.run", "text", "chat", "--model", model, "--prompt", "Once upon a"]
        XCTAssertNoThrow(try CLICapabilityGate.check(arguments: args + ["--seed", "5", "--image", "photo.png"]))
        for flags in [["--system", "role"], ["--reasoning-effort", "0.2"], ["--thinking"], ["--tools", "write_file"],
                      ["--lora", "a.safetensors"], ["--response-format", "json_object"], ["--context-size", "524289"]] {
            XCTAssertThrowsError(try CLICapabilityGate.check(arguments: args + flags), flags.joined(separator: " "))
        }
        let profile = try XCTUnwrap(ManagedModelCatalog.apiProfile(for: model))
        let capabilities = APIEngineCapabilities.catalog(profile)
        XCTAssertFalse(capabilities.supportsTools)
        XCTAssertFalse(capabilities.supportsReasoningEffort)
        XCTAssertTrue(capabilities.supportsVisionContentParts)
        func resolve(_ messages: [OpenAIChatMessage]) throws -> ChatRequest {
            try APIServerContract.chatRequest(
                from: OpenAIChatRequest(model: model, messages: messages),
                fallbackLoraPath: nil, contextSize: 8192, capabilities: capabilities, servedModelID: model
            )
        }
        let user = OpenAIChatMessage(role: "user", content: "  A story\n")
        XCTAssertEqual(try resolve([user]).messages.first?.content, user.content)
        XCTAssertThrowsError(try resolve([user, user]))
        let payload = """
        {"role":"user","content":[{"type":"text","text":"before "},{"type":"image_url","image_url":{"url":"file:///a.png"}},
          {"type":"text","text":" after"},{"type":"image_url","image_url":{"url":"file:///b.png"}}]}
        """
        let parts = try JSONDecoder().decode(OpenAIChatMessage.self, from: Data(payload.utf8))
        let ordered = try resolve([parts])
        XCTAssertEqual(try Inkling2Format.base.render(ordered), "before <|unused_200054|> after<|unused_200054|>")
    }

    func testRenamedBaseDirectoryServesWithTheBaseProfile() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("MySnapshot-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Data(#"{"model_type":"inkling2_loop","eos_token_id":199999}"#.utf8)
            .write(to: root.appendingPathComponent("config.json"))
        let server = try APIServe.parse(["--engine", "text-chat-inkling2", "--model", root.path])
        XCTAssertEqual(try server.resolveModelPath(), root.path)
        XCTAssertEqual(server.defaultRuntimeModelID(modelPath: root.path), Inkling2Resources.miniBaseModelID)
        let args = ["mere.run", "text", "chat", "--model", root.path, "--prompt", "Once", "--tools", "write_file"]
        XCTAssertThrowsError(try CLICapabilityGate.check(arguments: args))
    }

    func testServingRequiresInstalledCheckpoint() throws {
        let server = try APIServe.parse(["--engine", "text-chat-inkling2", "--model", "/missing-inkling2-checkpoint"])
        XCTAssertThrowsError(try server.resolveModelPath())
    }

    func testAPICapabilitiesRetainNativeToolHistoryAndSampling() throws {
        let profile = try XCTUnwrap(ManagedModelCatalog.spec(for: Inkling2Resources.modelID)?.apiProfile)
        let capabilities = APIEngineCapabilities.catalog(profile)
        XCTAssertTrue(capabilities.usesNativeToolHistory)
        XCTAssertTrue(capabilities.supportsVisionContentParts)
        XCTAssertTrue(capabilities.supportsTopK)
        XCTAssertTrue(capabilities.supportsRepetitionPenalty)
        XCTAssertTrue(capabilities.supportsReasoningEffort)
        XCTAssertFalse(capabilities.supportsStructuredOutputs)
    }
}
