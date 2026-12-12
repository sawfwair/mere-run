import Foundation
import XCTest
@testable import MereRunCore

final class Inkling2MiniBaseTests: XCTestCase {
    private let modelID = Inkling2Resources.miniBaseModelID

    func testPinnedBaseAndLocalCheckpointUseTheNativeDecoder() throws {
        let spec = try XCTUnwrap(ManagedModelCatalog.spec(for: "thinkingmachines/Inkling-2-Mini-Base"))
        XCTAssertEqual(spec.id, "vision-chat-inkling-2-mini-base")
        let source = try XCTUnwrap(spec.hubFallback)
        XCTAssertEqual(source.revision, "b733a3f3232b24bf3f8015d80ca16705d972d40a")
        XCTAssertFalse(source.patterns.contains("chat_template.jinja"))
        XCTAssertFalse(source.patterns.contains("mtp.safetensors"))
        XCTAssertTrue(source.patterns.contains("model-*.safetensors"))
        XCTAssertFalse(spec.runtimeAutoDownloadAllowed)
        XCTAssertEqual(spec.apiProfile?.contextWindow, 524_288)
        XCTAssertEqual(spec.apiProfile?.inputModalities, [.text, .image])
        XCTAssertEqual(spec.apiProfile?.toolCall, false)
        XCTAssertEqual(spec.apiProfile?.thinkingLevels, [])
        let manifest = MereRunModelManifest.template(for: .inkling2MiniBase)
        XCTAssertEqual(manifest.engine, .inkling2)
        XCTAssertEqual(manifest.variant, .base)
        XCTAssertEqual(manifest.sources?.first?.revision, source.revision)

        let root = FileManager.default.temporaryDirectory.appendingPathComponent("Base-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let config = root.appendingPathComponent("config.json")
        try Data(#"{"model_type":"inkling2_loop","eos_token_id":199999}"#.utf8).write(to: config)
        let index = #"{"weight_map":{"tensor":"model-00001-of-00001.safetensors"}}"#
        try Data(index.utf8).write(to: root.appendingPathComponent("model.safetensors.index.json"))
        for name in ["tokenizer_config.json", "tokenizer.json"] {
            try Data().write(to: root.appendingPathComponent(name))
        }
        let shard = root.appendingPathComponent("model-00001-of-00001.safetensors")
        XCTAssertEqual(spec.missingPaths(in: root, fileManager: .default), [shard])
        try Data().write(to: shard)
        XCTAssertTrue(spec.missingPaths(in: root, fileManager: .default).isEmpty)
        try manifest.write(to: root)
        let report = MereRunModelValidator.validate(modelRoot: root, expectedModelID: modelID)
        XCTAssertTrue(report.isValid, report.errors.joined(separator: "\n"))
        XCTAssertTrue(report.warnings.isEmpty, report.warnings.joined(separator: "\n"))
        for name in [modelID, Inkling2Resources.miniBaseRepository, root.path] {
            XCTAssertEqual(NativeChatRuntime.commandFamily(modelID: name), .inkling2MiniBase)
            guard case .textChatInkling2 = try NativeChatRuntime.command(modelID: name, modelPath: root.path) else {
                return XCTFail("Expected native Inkling 2")
            }
            XCTAssertThrowsError(try TextLoRATrainingOptions(data: "", output: "", model: name).resolvedTrainingFamily())
            for policy in [ChatDefaultPolicy.command, .openAI] {
                let resolved = try ChatRequestResolver.resolve(.init(messages: [.init(role: .user, content: "Once")]),
                                                              modelID: name, sampling: .init(), policy: policy)
                XCTAssertEqual(resolved.temperature, 1)
                XCTAssertEqual(resolved.topP, 1)
                XCTAssertFalse(resolved.showThinking)
            }
        }
        let format = try Inkling2Format.load(root: root, modelType: "inkling2_loop", eosTokenID: 199_999)
        XCTAssertFalse(format.usesChatProtocol)
        XCTAssertEqual(format.eosTokens(configured: 199_999, endSampling: 200_006), [199_999])
        try Data(#"{"model_type":"inkling2_loop","eos_token_id":200006}"#.utf8).write(to: config)
        XCTAssertEqual(NativeChatRuntime.commandFamily(modelID: root.path), .inkling2Mini)
        XCTAssertEqual(spec.missingPaths(in: root, fileManager: .default), [config])
        XCTAssertThrowsError(try Inkling2Format.load(root: root, modelType: "inkling2_loop", eosTokenID: 200_006))
    }

    func testRawPromptAndContinuationPreserveWhitespaceAndLiteralChannels() throws {
        let prompt = "  Roses are red,\n    "
        let request = ChatRequest(messages: [.init(role: .user, content: prompt)])
        let format = Inkling2Format.base
        XCTAssertEqual(try format.render(request), prompt)
        let continuation = "  prose <|content_thinking|> text <|end_message|><|content_invoke_tool_json|>{} \n"
        let parsed = format.parse(continuation, request: request)
        XCTAssertEqual(parsed.visible, continuation)
        XCTAssertNil(parsed.reasoning)
        XCTAssertTrue(parsed.toolCalls.isEmpty)
        XCTAssertEqual(format.trimming(continuation, sequences: []).text, continuation)
        let stopped = format.trimming(continuation, sequences: ["<|end_message|>", "text"])
        XCTAssertEqual(stopped.text, "  prose <|content_thinking|> ")
        XCTAssertEqual(stopped.matchedSequence, "text")
    }

    func testBaseImageLocationsAndUnsupportedChatInputs() throws {
        let format = Inkling2Format.base
        var request = ChatRequest(messages: [.init(role: .user, content: "Caption", imageUrl: "a.png")])
        XCTAssertEqual(try format.render(request), "<|unused_200054|>Caption")
        request.messages[0].contentBlocks = [.text("a"), .image(reference: "a.png", identity: "a"), .text("b")]
        XCTAssertEqual(try format.render(request), "a<|unused_200054|>b")
        request.messages.insert(.init(role: .system, content: "role"), at: 0)
        XCTAssertThrowsError(try format.render(request))
        request.messages.removeFirst()
        request.reasoningEffort = 0.2
        XCTAssertThrowsError(try format.render(request))
        request.reasoningEffort = nil
        request.maxContextTokens = 524_289
        XCTAssertThrowsError(try format.render(request))
    }
}
