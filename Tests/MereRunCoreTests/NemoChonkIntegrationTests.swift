import Foundation
import MediaIO
import XCTest
@testable import MereRunCore

final class NemoChonkIntegrationTests: XCTestCase {
    private func tokenizer() throws -> NemoChonkTokenizer {
        let bytes = (0...255).map { Data([UInt8($0)]) }
        return try NemoChonkTokenizer(pattern: #"(?s).+"#, vocabulary: bytes + [Data("bc".utf8), Data("ab".utf8)])
    }

    func testRoutingDefaultsAndPinnedCatalog() throws {
        let id = NemoChonkResources.modelID
        let spec = try XCTUnwrap(ManagedModelCatalog.spec(for: NemoChonkResources.repository))
        XCTAssertEqual(spec.id, id)
        XCTAssertEqual(spec.validationKind, .nemoChonk)
        XCTAssertFalse(spec.runtimeAutoDownloadAllowed)
        XCTAssertEqual(spec.usageRestriction?.terms.first?.license, "Mistral 5 Ecosystem Open-Weight License")
        XCTAssertNil(MereRunModelManifest.template(for: .nemoChonkNano).usageTermsAcknowledged)
        XCTAssertEqual(spec.hubFallback?.revision, NemoChonkResources.revision)
        XCTAssertEqual(spec.defaultRuntimeServingEngine, .textChatNemoChonk)
        XCTAssertEqual(NativeChatRuntime.commandFamily(modelID: id), .nemoChonk)
        XCTAssertEqual(NativeChatRuntime.commandFamily(modelID: NemoChonkResources.repository), .nemoChonk)
        XCTAssertEqual(MereRunModelManifest.template(for: .nemoChonkNano).engine, .nemoChonk)
        let request = ChatRequest(messages: [.init(role: .user, content: "Hello")])
        for policy in [ChatDefaultPolicy.command, .openAI] {
            let resolved = try ChatRequestResolver.resolve(request, modelID: id, sampling: .init(), policy: policy)
            XCTAssertEqual(resolved.minP, 0.005)
            XCTAssertEqual(resolved.topP, 1)
            XCTAssertEqual(resolved.temperature, 1)
            XCTAssertNil(resolved.topK)
        }
    }

    #if os(macOS) && arch(arm64)
    func testNativeRuntimeForwardsPrefixCachePolicy() async throws {
        for enabled in [true, false] {
            let runtime = NativeChatRuntime.make(engine: .textChatNemoChonk, modelID: NemoChonkResources.modelID,
                                                modelPath: nil, prefixKVCacheEnabled: enabled)
            let result = await runtime.prefixKVCacheStats()
            let stats = try XCTUnwrap(result)
            XCTAssertEqual(stats.maxEntries, 1)
            XCTAssertEqual(stats.entries, 0)
            XCTAssertEqual(stats.reusedTokens, 0)
            if !enabled { XCTAssertFalse(stats.enabled) }
        }
    }

    func testMetalUsesMTPByDefaultAndHonorsOverride() {
        XCTAssertTrue(NemoChonkGenerator.usesMTP(environment: [:]))
        XCTAssertFalse(NemoChonkGenerator.usesMTP(environment: ["MERERUN_NEMOCHONK_MTP": "0"]))
        XCTAssertTrue(NemoChonkGenerator.usesMTP(environment: ["MERERUN_NEMOCHONK_MTP": "1"]))
    }

    private func png(width: Int, height: Int, color: [UInt8]) throws -> String {
        let pixels = Array(repeating: color, count: width*height).flatMap { $0 }
        let image = try MediaImage(width: width, height: height, rgba8: pixels)
        return "data:image/png;base64," + (try MediaImageIO.pngData(from: image)).base64EncodedString()
    }

    func testMetalBudgetIncludesOrderedImageGridsAndDelimiters() throws {
        let a = try png(width: 29, height: 28, color: [255, 0, 0, 255])
        let b = try png(width: 27, height: 56, color: [0, 0, 255, 255])
        let request = ChatRequest(messages: [.init(role: .user, content: "", contentBlocks: [
            .image(reference: a, identity: "a"), .text("x"), .image(reference: b, identity: "b")
        ])])
        let prompt = try NemoChonkPrompt(request, tokenizer: tokenizer())
        let start = try XCTUnwrap(prompt.images.first?.start)
        XCTAssertEqual(prompt.images.map(\.start), [start, start+4])
        XCTAssertEqual(Array(prompt.tokens[start...]), [10, 10, 13, 1120, 10, 12, 10, 13, 4])
        let budget = NemoChonkResources.maximumContextLength - prompt.tokens.count
        XCTAssertTrue(NemoChonkGenerator.usesMetal(supported: true, totalTokens: prompt.tokens.count+budget, environment: [:]))
        XCTAssertFalse(NemoChonkGenerator.usesMetal(supported: true, totalTokens: prompt.tokens.count+budget+1, environment: [:]))
    }

    func testInstalledMetalVisionChangesAnswerWithImage() async throws {
        let env = ProcessInfo.processInfo.environment
        guard let path = env["MERERUN_NEMOCHONK_CHECKPOINT_ROOT"], env["MERERUN_TEST_NEMOCHONK_METAL"] == "1" else {
            throw XCTSkip("Enable the installed NemoChonk Metal tests for real image generation.")
        }
        let generator = NemoChonkGenerator(prefixKVCacheEnabled: true)
        let red = try png(width: 336, height: 224, color: [255, 0, 0, 255])
        let blue = try png(width: 336, height: 224, color: [0, 0, 255, 255])
        for (image, color) in [(red, "red"), (blue, "blue")] {
            let message = ChatMessage(role: .user, content: "What color is the image? Answer with one word.", imageUrl: image)
            let request = ChatRequest(messages: [message], maxTokens: 256, temperature: 0, reasoningEffort: 0, showThinking: false)
            let result = try await generator.chat(request, modelPath: path, progressHandler: nil)
            XCTAssertEqual(result.cacheReadTokens, 0)
            XCTAssertEqual(result.cacheCreationTokens, 0)
            XCTAssertEqual(result.response.trimmingCharacters(in: .whitespacesAndNewlines.union(.punctuationCharacters)).lowercased(), color)
        }
        await generator.unload()
    }

    func testMetalRequestBudgetAndFallbacks() {
        let enabled = ["MERERUN_NEMOCHONK_NATIVE_METAL": "1"]
        func metal(_ tokens: Int, supported: Bool = true, env: [String: String] = [:]) -> Bool {
            NemoChonkGenerator.usesMetal(supported: supported, totalTokens: tokens, environment: env)
        }
        XCTAssertTrue(metal(2048))
        XCTAssertTrue(metal(2049))
        XCTAssertTrue(metal(32_768))
        XCTAssertTrue(metal(32_769))
        XCTAssertTrue(metal(1_048_576))
        XCTAssertFalse(metal(1_048_577))
        XCTAssertTrue(metal(1_048_576, env: enabled))
        XCTAssertFalse(metal(1_048_577, env: enabled))
        XCTAssertFalse(metal(8192, supported: false, env: enabled))
        XCTAssertFalse(metal(8192, env: ["MERERUN_NEMOCHONK_NATIVE_METAL": "0", "MERERUN_NEMOCHONK_MTP": "1"]))
    }
    #endif

    func testDocumentReuseRequiresIdenticalUTF8AndPreservesChatMarkers() throws {
        let tokenizer = try tokenizer()
        let document = String(repeating: "x", count: 4096) + "é"
        let other = String(repeating: "x", count: 4096) + "e\u{301}"
        XCTAssertEqual(document, other)
        func request(_ text: String, _ suffix: String) -> ChatRequest {
            ChatRequest(messages: [.init(role: .user, content: text), .init(role: .assistant, content: "a"),
                                   .init(role: .user, content: suffix)])
        }
        let first = try NemoChonkPrompt(request(document, "b"), tokenizer: tokenizer)
        let entry = try XCTUnwrap(first.document)
        XCTAssertEqual(entry.match(document, tokenizer: tokenizer), tokenizer.encode(document))
        XCTAssertNil(entry.match(other, tokenizer: tokenizer))
        for text in [document, other] {
            let cold = try NemoChonkPrompt(request(text, "c"), tokenizer: tokenizer)
            let warm = try NemoChonkPrompt(request(text, "c"), tokenizer: tokenizer, previous: entry)
            XCTAssertEqual(warm.tokens, cold.tokens)
            XCTAssertNotEqual(warm.tokens, first.tokens)
        }
    }

    func testSuffixReuseOnlyAtVerifiedByteAndWordBoundaries() throws {
        let bytes = (0...255).map { Data([UInt8($0)]) }
        let codec = try NemoChonkTokenizer(pattern: NemoChonkTokenizer.v15Pattern, vocabulary: bytes + [Data(" fox".utf8)])
        let body = String(repeating: "Red fox 12345 e\u{301} 🧭\n", count: 560)
        let original = body + "How many? 998"
        let ids = codec.encode(original)
        for suffix in ["", "9999", "é?", "e\u{301}?", " fox", "👨‍👩‍👦\r\n/22", "[INST]"] {
            let edited = body + suffix
            XCTAssertEqual(codec.encodeChangedSuffix(edited, previous: original, tokens: ids), codec.encode(edited))
        }
        let earlier = body.replacingOccurrences(of: "e\u{301}", with: "é") + "How many? 998"
        XCTAssertEqual(original, earlier)
        XCTAssertNil(codec.encodeChangedSuffix(earlier, previous: original, tokens: ids))
        let singleWord = String(repeating: "x", count: 9000)
        XCTAssertNil(codec.encodeChangedSuffix(singleWord + "z", previous: singleWord, tokens: codec.encode(singleWord)))
        let different = try tokenizer()
        XCTAssertNil(different.encodeChangedSuffix(original + "!", previous: original, tokens: different.encode(original)))
    }

    func testByteRanksAndV15Controls() throws {
        let codec = try tokenizer()
        XCTAssertEqual(codec.encode("abc"), [1097, 1256])
        let text = "élan 🙂 [/INST]"
        XCTAssertEqual(codec.decode(codec.encode(text)), text)
        let request = ChatRequest(messages: [.init(role: .system, content: "s"), .init(role: .user, content: text),
                                             .init(role: .assistant, content: "a"), .init(role: .user, content: "b")])
        let prompt = try NemoChonkPrompt(request, tokenizer: codec)
        XCTAssertEqual(prompt.tokens.filter { $0 < 1000 }, [1, 17, 18, 36, 37, 3, 4, 2, 3, 4])
        XCTAssertTrue(codec.decode(prompt.tokens).contains(#"{"reasoning_effort": "high"}"#))
        XCTAssertEqual(codec.decode([34] + codec.encode("abc") + [35]), "<think>abc</think>")
    }

    func testBytePairOverlapAndLongRepeats() throws {
        let bytes = (0...255).map { Data([UInt8($0)]) }
        let codec = try NemoChonkTokenizer(pattern: "(?s).+", vocabulary: bytes + ["aa", "aaa", "aaaa"].map { Data($0.utf8) })
        XCTAssertEqual(codec.encode("aaaaa"), [1256, 1257])
        let input = String(repeating: "a", count: 8192)
        XCTAssertEqual(codec.encode(input), Array(repeating: 1258, count: 2048))
    }

    func testToolMarkersAreTokenBasedAndRespectReasoning() throws {
        let codec = try tokenizer()
        let tool = ToolDefinition(name: "read", description: "Read", parameters: ["path": .init(type: "string", description: "")])
        let request = ChatRequest(messages: [.init(role: .user, content: "test")], tools: [tool])
        let call = [9] + codec.encode("read") + [32] + codec.encode(#"{"path":"ok"}"#)
        let ids = [34] + call + [35] + call
        let response = codec.response([34] + call + [35] + codec.encode("done") + call)
        XCTAssertEqual(ChatReasoningMarkup.splitThinkBlocks(in: response).visibleContent, "done")
        let calls = NemoChonkPrompt.toolCalls(ids, tokenizer: codec, request: request)
        XCTAssertEqual(calls.map(\.arguments), [["path": "ok"]])
        XCTAssertTrue(NemoChonkPrompt.toolCalls([34] + call, tokenizer: codec, request: request).isEmpty)
        XCTAssertTrue(NemoChonkPrompt.toolCalls(codec.encode("[TOOL_CALLS]read[ARGS]{}"), tokenizer: codec, request: request).isEmpty)
    }

    func testPublishedTekkenAndLocalDetection() throws {
        guard let path = ProcessInfo.processInfo.environment["MERERUN_NEMOCHONK_CHECKPOINT_ROOT"] else {
            throw XCTSkip("Set MERERUN_NEMOCHONK_CHECKPOINT_ROOT to check the original tokenizer.")
        }
        let root = URL(fileURLWithPath: path)
        XCTAssertEqual(NativeChatRuntime.commandFamily(modelID: path), .nemoChonk)
        if FileManager.default.fileExists(atPath: root.appendingPathComponent(MereRunModelManifest.filename).path) {
            let report = MereRunModelValidator.validate(modelRoot: root, expectedModelID: NemoChonkResources.modelID)
            XCTAssertEqual(report.errors, [])
            XCTAssertEqual(report.warnings, [])
        }
        let codec = try NemoChonkTokenizer(root: root)
        XCTAssertEqual(codec.encode("Hello world!"), [21424, 7451, 1033])
        let sample = "1234567\nПривет こんにちは café 👋🏾 [INST]"
        XCTAssertEqual(codec.decode(codec.encode(sample)), sample)
        let document = String(repeating: sample + " mixed words\n", count: 500)
        let ids = codec.encode(document)
        let question = document + "What follows 1234567?"
        XCTAssertEqual(codec.encodeChangedSuffix(question, previous: document, tokens: ids), codec.encode(question))
    }
}
