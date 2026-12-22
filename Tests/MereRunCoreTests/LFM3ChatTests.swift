import Foundation
import XCTest
@testable import MereRunCore

final class LFM3ChatTests: MereRunCoreTestCase {
    func testCatalogPinsBothCheckpointsAndTheRightProjector() throws {
        for (model, vision) in [(LFM3Resources.text, false), (LFM3Resources.vision, true)] {
            let spec = try XCTUnwrap(ManagedModelCatalog.spec(forExactID: model.id))
            XCTAssertEqual(ManagedModelCatalog.spec(for: model.repository)?.id, model.id)
            XCTAssertEqual(spec.validationKind, .lfm3)
            XCTAssertFalse(spec.runtimeAutoDownloadAllowed)
            XCTAssertEqual(spec.usageRestriction?.terms.map(\.component), ["model", "target", "dflash2"])
            XCTAssertEqual(spec.mountedHubFallbacks.map(\.destinationPath), ["target", "dflash2"])
            XCTAssertEqual(spec.mountedHubFallbacks.map(\.hubFallback.repoId),
                           [model.repository + "-GGUF", model.repository + "-DFlash2-GGUF"])
            XCTAssertTrue(spec.mountedHubFallbacks.allSatisfy { $0.hubFallback.revision.count == 40 })
            XCTAssertEqual(spec.mountedHubFallbacks[0].hubFallback.patterns.contains { $0.contains("mmproj") }, vision)
            XCTAssertEqual(spec.apiProfile?.servingEngine, .textChatLFM3)
            XCTAssertEqual(spec.apiProfile?.contextWindow, vision ? 128_000 : 262_144)
            XCTAssertEqual(spec.apiProfile?.inputModalities, vision ? [.text, .image] : [.text])
            XCTAssertEqual(NativeChatRuntime.commandFamily(modelID: model.id), vision ? .lfm3VL : .lfm3)
            XCTAssertEqual(NativeChatRuntime.commandFamily(modelID: model.repository), vision ? .lfm3VL : .lfm3)
        }
    }

    func testLocalRootRoutingAndMissingPairedFiles() throws {
        let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appending(path: "config.json")
        try Data(#"{"model_type":"lfm3_vl"}"#.utf8).write(to: file)
        XCTAssertEqual(NativeChatRuntime.commandFamily(modelID: root.path), .lfm3VL)
        let missing = LFM3Resources.vision.validationMessages(in: root)
        XCTAssertTrue(missing.contains { $0.contains("dflash2/LFM3-VL-2B-DFlash2-Q4_0.gguf") })
        XCTAssertTrue(missing.contains { $0.contains("target/mmproj-LFM3-VL-2B-F16.gguf") })
        try Data(#"{"model_type":"lfm3"}"#.utf8).write(to: file)
        XCTAssertEqual(NativeChatRuntime.commandFamily(modelID: root.path), .lfm3)
        try Data(#"{"model_type":"lfm2_vl"}"#.utf8).write(to: file)
        XCTAssertNil(LFM3Resources.localModelRoot(for: root.path))
        XCTAssertEqual(NativeChatRuntime.commandFamily(modelID: root.path), .lfm2VL)
    }

    func testDefaultsAndExplicitSampling() throws {
        let request = ChatRequest(messages: [.init(role: .user, content: "hi")])
        for model in [LFM3Resources.text, .vision] {
            for policy in [ChatDefaultPolicy.command, .openAI] {
                let defaults = try ChatRequestResolver.resolve(request, modelID: model.id, sampling: .init(), policy: policy)
                XCTAssertEqual(defaults.temperature, 0.1)
                XCTAssertEqual(defaults.topP, 1)
                XCTAssertEqual(defaults.topK, 50)
                XCTAssertEqual(defaults.repetitionPenalty, 1.1)
                XCTAssertTrue(defaults.showThinking)
                let override = try ChatRequestResolver.resolve(request, modelID: model.id,
                    sampling: .init(temperature: 0.2, topP: 0.85, topK: 0, thinking: false, repetitionPenalty: 1),
                    policy: policy)
                XCTAssertEqual(override.topP, 0.85)
                XCTAssertEqual(override.topK, 0)
                XCTAssertEqual(override.repetitionPenalty, 1)
                XCTAssertFalse(override.showThinking)
            }
        }
        XCTAssertEqual(try LFM3Generator.draftNodes(environment: [:]), 15)
        XCTAssertEqual(try LFM3Generator.draftNodes(environment: ["MERERUN_LFM3_DFLASH2": "off"]), 0)
        XCTAssertEqual(try LFM3Generator.draftNodes(environment: ["MERERUN_LFM3_DFLASH2_TREE_NODES": "7"]), 7)
        XCTAssertThrowsError(try LFM3Generator.draftNodes(environment: ["MERERUN_LFM3_DFLASH2_TREE_NODES": "16"]))
    }

    func testPromptPreservesImageOrderAndDropsOldThinking() throws {
        let request = ChatRequest(messages: [
            .init(role: .system, content: "Be concise."),
            .init(role: .user, content: "Earlier"),
            .init(role: .assistant, content: "<think>private</think>Done."),
            .init(role: .user, blocks: [.image(reference: "a", identity: "1"), .text(" Compare "),
                                        .image(reference: "b", identity: "2")]),
        ], showThinking: false)
        let prompt = try LFM3Prompt(request)
        XCTAssertEqual(prompt.references, ["a", "b"])
        let image = "<|vision_start|><|image|><|vision_end|>"
        XCTAssertEqual(prompt.text,
            "<|startoftext|><|im_start|>system\nBe concise.<|im_end|>\n<|im_start|>user\nEarlier<|im_end|>\n"
            + "<|im_start|>assistant\n<think></think>Done.<|im_end|>\n"
            + "<|im_start|>user\n\(image) Compare \(image)<|im_end|>\n<|im_start|>assistant\n<think></think>")
    }

    func testNativeToolHistoryAndThinking() throws {
        let request = ChatRequest(messages: [
            .init(role: .user, content: "Double it"),
            .init(role: .assistant, content: "", reasoningContent: "Use math.",
                  toolCalls: [.init(name: "double", arguments: ["number": .number(7)])]),
            .init(role: .tool, content: "14", toolCallID: "id")
        ], showThinking: true, tools: [
            .init(name: "double", description: "Double an integer", parameters: ["number": .init(type: "integer", description: "n")])
        ])
        let prompt = try LFM3Prompt(request).text
        XCTAssertTrue(prompt.contains("<|im_start|>system\n<tools>\n"))
        XCTAssertTrue(prompt.contains("<think>Use math.</think><tool_call>\n<function=double>\n<parameter=number>\n7\n</parameter>"))
        XCTAssertTrue(prompt.hasSuffix("<|im_start|>tool\n<tool_response>\n14\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>"))
    }

    func testToolResponseChunksRespectCallIDsAndImageOrder() throws {
        let request = ChatRequest(messages: [
            .init(role: .user, content: "Details?"),
            .init(role: .tool, content: "first", toolCallID: "a"),
            .init(role: .tool, content: "", toolCallID: "a", contentBlocks: [
                .text("second"), .image(reference: "map", identity: "1")
            ]),
            .init(role: .tool, content: "third", toolCallID: "a"),
            .init(role: .tool, content: "fourth", toolCallID: "b"),
            .init(role: .tool, content: "fifth"),
            .init(role: .tool, content: "sixth")
        ], showThinking: false)
        let prompt = try LFM3Prompt(request)
        XCTAssertEqual(prompt.references, ["map"])
        let results = ["first\nsecond\n<|vision_start|><|image|><|vision_end|>\nthird", "fourth", "fifth", "sixth"]
        XCTAssertEqual(prompt.text, "<|startoftext|><|im_start|>user\nDetails?<|im_end|>\n"
            + results.map { "<|im_start|>tool\n<tool_response>\n\($0)\n</tool_response><|im_end|>\n" }.joined()
            + "<|im_start|>assistant\n<think></think>")
    }

    func testToolReferencesRenderOnlyDefinitionsOnThisRequest() throws {
        let tools = ["area", "time"].map { ToolDefinition(name: $0, description: "Look up \($0)", parameters: [:]) }
        var request = ChatRequest(messages: [
            .init(role: .user, content: "Details?"),
            .init(role: .tool, content: "", toolCallID: "a", contentBlocks: [.text("found"), .toolReference("area")]),
            .init(role: .tool, content: "", toolCallID: "a", contentBlocks: [
                .toolReference("time"), .text("end"), .toolReference("area")
            ])
        ], showThinking: false, tools: tools)
        let schema = #"{"properties": {}, "required": [], "type": "object"}"#
        let area = #"{"name": "area", "description": "Look up area", "parameters": \#(schema)}"#
        let time = #"{"name": "time", "description": "Look up time", "parameters": \#(schema)}"#
        XCTAssertEqual(try LFM3Prompt(request).text,
            "<|startoftext|><|im_start|>system\n<tools>\n\(area)\n\(time)\n</tools><|im_end|>\n"
            + "<|im_start|>user\nDetails?<|im_end|>\n<|im_start|>tool\n<tool_response>\nfound\n"
            + "<additional_tools>\n\(area)\n\(time)\n</additional_tools>\nend\n"
            + "<additional_tools>\n\(area)\n</additional_tools>\n</tool_response><|im_end|>\n"
            + "<|im_start|>assistant\n<think></think>")
        request.tools = [tools[0]]
        XCTAssertThrowsError(try LFM3Prompt(request))
    }

    func testWrappedAndEmptyToolResponses() throws {
        let request = ChatRequest(messages: [
            .init(role: .user, content: "Details?"),
            .init(role: .tool, content: "<tool_response>\nalready wrapped\n</tool_response>", toolCallID: "a"),
            .init(role: .tool, content: "", toolCallID: "b", contentBlocks: []),
            .init(role: .tool, content: "", toolCallID: "c")
        ], showThinking: false)
        XCTAssertEqual(try LFM3Prompt(request).text, "<|startoftext|><|im_start|>user\nDetails?<|im_end|>\n"
            + ["already wrapped", "", ""].map { "<|im_start|>tool\n<tool_response>\n\($0)\n</tool_response><|im_end|>\n" }.joined()
            + "<|im_start|>assistant\n<think></think>")
    }

    func testSplitChannelMarkersAndToolsStayOutOfVisibleEvents() {
        for thinking in [false, true] {
            var stream = LFM3GenerationStream(showThinking: thinking, stops: ["<stop>"], parseTools: true, handler: nil)
            var fragments = ["private</thi", "nk>visible<to", "ol_call>\n<function=double>\n", "</function>\n</tool_call>"]
            if !thinking { fragments[0] = "<thi" + "nk>" + fragments[0] }
            for id in fragments.indices {
                XCTAssertTrue(stream.append(id) { fragments[$0[0]] })
            }
            stream.finish { fragments[$0[0]] }
            XCTAssertEqual(stream.events, thinking ? [.reasoning("private"), .text("visible")] : [.text("visible")])
        }
    }

    func testInstalledPairsPublishAndResolveFromAnIsolatedRoot() throws {
        let env = ProcessInfo.processInfo.environment
        guard let text = env["MERERUN_TEST_LFM3_ROOT"], let vision = env["MERERUN_TEST_LFM3_VL_ROOT"] else {
            throw XCTSkip("Provide both locally accepted LFM3 snapshots to test managed model assembly")
        }
        let files = FileManager.default
        let root = files.temporaryDirectory.appending(path: UUID().uuidString)
        defer { try? files.removeItem(at: root) }
        let resolver = ModelResolver(locations: ModelLocationSnapshot(primaryRoot: root))
        for (bundle, path) in [(LFM3Resources.text, text), (.vision, vision)] {
            let spec = bundle.spec
            let source = URL(fileURLWithPath: path)
            let mounts = spec.mountedHubFallbacks.map { ($0, source.appending(path: $0.destinationPath)) }
            let install = try ManagedModelResolver.publishManagedInstall(
                for: spec, snapshotURL: source, mountedSnapshots: mounts, modelDir: root.appending(path: spec.id),
                usageTermsAcknowledged: true, fileManager: files)
            XCTAssertEqual(install.manifest?.usageTermsAcknowledged, true)
            XCTAssertEqual(install.manifest?.usageTerms?.map(\.component), ["model", "target", "dflash2"])
            XCTAssertTrue(ManagedModelResolver.isManagedInstallComplete(spec: spec, at: install.installURL))
            let resolved = try resolver.resolve(XCTUnwrap(spec.modelID))
            XCTAssertTrue(bundle.validationMessages(in: resolved.rootURL).isEmpty)
        }
    }

    func testInstalledToolReturnsTypedArgumentsWithoutMarkup() async throws {
        guard let path = ProcessInfo.processInfo.environment["MERERUN_TEST_LFM3_ROOT"] else {
            throw XCTSkip("Set MERERUN_TEST_LFM3_ROOT for tool generation")
        }
        let runtime = try NativeChatRuntime.command(modelID: LFM3Resources.text.id, modelPath: path)
        let request = ChatRequest(messages: [.init(role: .user, content: "Use the get_weather tool for Paris.")],
            maxTokens: 96, temperature: 0, showThinking: false, tools: [
                .init(name: "get_weather", description: "Get the weather in a city",
                      parameters: ["city": .init(type: "string", description: "City name")])
            ])
        let response = try await runtime.chat(request, progressHandler: nil)
        XCTAssertEqual(response.toolCalls?.first?.name, "get_weather")
        XCTAssertEqual(response.toolCalls?.first?.jsonArguments?["city"], .string("Paris"))
        XCTAssertFalse(response.response.contains("<tool_call>"))
        await runtime.unload()
    }

    func testStreamHoldsIncompleteBytesAndPartialStop() {
        var stream = LFM3GenerationStream(showThinking: false, stops: ["END"], handler: nil)
        func decode(_ ids: [Int]) -> String { String(decoding: ids.map(UInt8.init), as: UTF8.self) }
        for byte in "🌊E".utf8 { XCTAssertTrue(stream.append(Int(byte), decode: decode)) }
        XCTAssertEqual(stream.text, "🌊")
        XCTAssertTrue(stream.append(78, decode: decode))
        XCTAssertFalse(stream.append(68, decode: decode))
        stream.finish(decode: decode)
        XCTAssertEqual(stream.text, "🌊")
        XCTAssertEqual(stream.matchedStop, "END")
    }

    func testInstalledTextRuntimeTokenizationAndStreamingStop() async throws {
        guard let path = ProcessInfo.processInfo.environment["MERERUN_TEST_LFM3_ROOT"] else {
            throw XCTSkip("Set MERERUN_TEST_LFM3_ROOT for real chat tests")
        }
        let runtime = try NativeChatRuntime.command(modelID: LFM3Resources.text.id, modelPath: path)
        var request = ChatRequest(messages: [.init(role: .user, content: "What is the capital of France?")],
                                  maxTokens: 48, temperature: 0, showThinking: false)
        let prompt = try await runtime.preparePrompt(request)
        XCTAssertEqual(prompt.tokens, [124894, 124899, 5922, 207, 2992, 355, 278, 5205, 302, 3980, 39, 124900,
                                       207, 124899, 63514, 207, 124901, 124902])
        request.stopSequences = ["Paris"]
        let response = try await runtime.chat(request, progressHandler: nil)
        XCTAssertEqual(response.finishReason, .stopSequence)
        XCTAssertEqual(response.matchedStopSequence, "Paris")
        XCTAssertFalse(response.response.contains("Paris"))
        XCTAssertEqual(response.promptTokens, prompt.tokens.count)
        await runtime.unload()
    }
}
