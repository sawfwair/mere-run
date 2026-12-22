@testable import StudioKit
import XCTest

@MainActor
final class StudioLibraryStoreTests: XCTestCase {
    func testLibraryPersistsAndReloadsItems() throws {
        let url = try temporaryLibraryURL()
        let store = StudioLibraryStore(libraryURL: url)
        let item = StudioLibraryItem(
            id: UUID(),
            mode: .createImage,
            prompt: "a small brass lamp",
            inputURL: nil,
            outputURL: URL(fileURLWithPath: "/tmp/lamp.png"),
            createdAt: Date(),
            updatedAt: Date(),
            status: .completed,
            exitCode: 0,
            commandPreview: "mere.run image generate",
            outputText: nil
        )

        store.upsert(item)

        let reloaded = StudioLibraryStore(libraryURL: url)
        XCTAssertEqual(reloaded.items.count, 1)
        XCTAssertEqual(reloaded.items.first?.id, item.id)
        XCTAssertEqual(reloaded.items.first?.mode, .createImage)
        XCTAssertEqual(reloaded.items.first?.prompt, "a small brass lamp")
        XCTAssertEqual(reloaded.items.first?.outputURL?.path, "/tmp/lamp.png")
        XCTAssertEqual(reloaded.items.first?.status, .completed)
        XCTAssertEqual(reloaded.items.first?.exitCode, 0)
        XCTAssertEqual(reloaded.items.first?.commandPreview, "mere.run image generate")
    }

    func testLayerPlacementPersistsAndResetRemovesTheOverride() throws {
        let library = try temporaryLibraryURL()
        let store = StudioLibraryStore(libraryURL: library)
        let composite = URL(fileURLWithPath: "/tmp/layers/composite.png")
        let layer = URL(fileURLWithPath: "/tmp/layers/layer-01.png")
        var item = StudioLibraryItem(
            id: UUID(), mode: .createImage, prompt: "", inputURL: nil, outputURL: composite,
            createdAt: Date(), updatedAt: Date(), status: .completed, exitCode: 0,
            commandPreview: "mere.run image decompose", outputText: nil
        )
        item.artifactURLs = [layer]
        item.artifactRoles = [layer.path: "layer"]
        store.upsert(item)

        let outside = StudioLayerOffset(x: 920, y: -300)
        store.setLayerOffset(outside, for: layer, in: item.id)
        store.setLayerOffset(outside, for: composite, in: item.id)
        let reloaded = StudioLibraryStore(libraryURL: library)
        XCTAssertEqual(reloaded.items.first?.layerOffset(for: layer), outside)
        XCTAssertEqual(reloaded.items.first?.layerOffset(for: composite), .zero)

        reloaded.setLayerOffset(.zero, for: layer, in: item.id)
        XCTAssertNil(StudioLibraryStore(libraryURL: library).items.first?.layerOffsets)
    }

    func testLibraryCompletionUpdatesRunningItem() throws {
        let url = try temporaryLibraryURL()
        let store = StudioLibraryStore(libraryURL: url)
        let request = try StudioCommandAdapter.makeRequest(
            mode: .createImage,
            draft: {
                var draft = StudioDraft()
                draft.reset(for: .createImage)
                draft.prompt = "a blue plate"
                return draft
            }(), source: .contract
        )

        store.start(request: request, commandPreview: "preview", source: .contract)
        store.complete(
            id: request.id,
            exitCode: 0,
            outputURL: URL(fileURLWithPath: "/tmp/plate.png"),
            outputText: nil,
            commandPreview: "preview"
        )

        XCTAssertEqual(store.items.first?.status, .completed)
        XCTAssertEqual(store.items.first?.exitCode, 0)
        XCTAssertEqual(store.items.first?.outputURL?.path, "/tmp/plate.png")
    }

    func testAdvancedRunPersistsTypedDraftAndAllArtifacts() throws {
        let url = try temporaryLibraryURL()
        let store = StudioLibraryStore(libraryURL: url)
        let template = try XCTUnwrap(CommandCatalog.template(id: .musicTrainAdapter))
        var draft = template.defaultDraft()
        draft.inputPath = "/tmp/music-dataset.jsonl"
        draft.outputPath = "/tmp/my-style.safetensors"
        let request = StudioRunRequest(
            mode: template.libraryMode,
            templateID: template.id,
            template: template,
            draft: draft
        )

        store.start(request: request, commandPreview: "mere.run music train-adapter", source: .contract)
        store.complete(
            id: request.id,
            exitCode: 0,
            outputURL: URL(fileURLWithPath: draft.outputPath),
            outputText: nil,
            commandPreview: "mere.run music train-adapter",
            artifactURLs: [
                URL(fileURLWithPath: draft.outputPath),
                URL(fileURLWithPath: "/tmp/my-style.loss.csv"),
            ]
        )

        let reloaded = StudioLibraryStore(libraryURL: url)
        let item = try XCTUnwrap(reloaded.items.first)
        XCTAssertEqual(item.templateID, .musicTrainAdapter)
        XCTAssertEqual(item.commandDraft, draft.withoutSecrets)
        XCTAssertEqual(item.displayKindTitle, "Train music adapter")
        XCTAssertEqual(item.allArtifactURLs.count, 2)
    }

    func testRunningLibraryItemStartsWithoutOutputAndCanPublishOutput() throws {
        let url = try temporaryLibraryURL()
        let store = StudioLibraryStore(libraryURL: url)
        let request = try StudioCommandAdapter.makeRequest(
            mode: .createImage,
            draft: {
                var draft = StudioDraft()
                draft.reset(for: .createImage)
                draft.prompt = "a blue plate"
                return draft
            }(), source: .contract
        )

        store.start(request: request, commandPreview: "preview", source: .contract)
        XCTAssertNil(store.items.first?.outputURL)

        store.updateOutput(id: request.id, outputURL: URL(fileURLWithPath: "/tmp/plate.png"))

        XCTAssertEqual(store.items.first?.status, .running)
        XCTAssertEqual(store.items.first?.outputURL?.path, "/tmp/plate.png")
    }

    func testLibraryCompletionPersistsStdoutOnlyRuns() throws {
        let url = try temporaryLibraryURL()
        let store = StudioLibraryStore(libraryURL: url)
        let request = try StudioCommandAdapter.makeRequest(
            mode: .chat,
            draft: {
                var draft = StudioDraft()
                draft.reset(for: .chat)
                draft.prompt = "Hello"
                return draft
            }(), source: .contract
        )

        store.start(request: request, commandPreview: "preview", source: .contract)
        store.complete(
            id: request.id,
            exitCode: 0,
            outputURL: nil,
            outputText: "Hi from local chat.",
            commandPreview: "preview"
        )

        let item = try XCTUnwrap(store.items.first)
        XCTAssertEqual(item.status, .completed)
        XCTAssertNil(item.outputURL)
        XCTAssertEqual(item.outputText, "Hi from local chat.")

        let reloaded = StudioLibraryStore(libraryURL: url)
        XCTAssertEqual(reloaded.items.first?.outputText, "Hi from local chat.")
    }

    func testCorruptLibraryRecoversToEmptyList() throws {
        let url = try temporaryLibraryURL()
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        try Data("not json".utf8).write(to: url)

        let store = StudioLibraryStore(libraryURL: url)

        XCTAssertTrue(store.items.isEmpty)
        XCTAssertFalse(FileManager.default.fileExists(atPath: url.path))
    }

    func testConversationAppendsBuildOrderedThreadAndPersist() throws {
        let url = try temporaryLibraryURL()
        let store = StudioLibraryStore(libraryURL: url)
        let conversationID = UUID()

        store.appendUser(
            conversationID: conversationID, mode: .chat, model: "text-chat-gemma4",
            systemPrompt: "You are helpful.", content: "hi"
        )
        store.appendAssistant(conversationID: conversationID, content: "hello", exitCode: 0)
        store.appendUser(
            conversationID: conversationID, mode: .chat, model: "text-chat-gemma4",
            systemPrompt: "You are helpful.", content: "and now?"
        )

        let reloaded = StudioLibraryStore(libraryURL: url)
        XCTAssertEqual(reloaded.items.count, 1)
        let item = try XCTUnwrap(reloaded.items.first)
        XCTAssertEqual(item.messages?.map(\.role), [.user, .assistant, .user])
        XCTAssertEqual(item.messages?.map(\.content), ["hi", "hello", "and now?"])
        XCTAssertEqual(item.systemPrompt, "You are helpful.")
        XCTAssertEqual(item.model, "text-chat-gemma4")
        XCTAssertEqual(item.displayTitle, "hi")
    }

    func testFailedAssistantTurnIsMarkedButThreadKept() throws {
        let url = try temporaryLibraryURL()
        let store = StudioLibraryStore(libraryURL: url)
        let conversationID = UUID()
        store.appendUser(
            conversationID: conversationID, mode: .chat, model: nil, systemPrompt: nil, content: "hi"
        )
        store.appendAssistant(conversationID: conversationID, content: "boom", exitCode: 15)

        XCTAssertEqual(store.items.count, 1)
        let item = try XCTUnwrap(store.items.first)
        XCTAssertEqual(item.status, .failed)
        XCTAssertEqual(item.messages?.last?.failed, true)
        XCTAssertNil(item.messages?.last?.cancelled)
    }

    func testAppendAssistantOnUnknownConversationIsNoOp() throws {
        let url = try temporaryLibraryURL()
        let store = StudioLibraryStore(libraryURL: url)
        store.appendAssistant(conversationID: UUID(), content: "orphan", exitCode: 0)
        XCTAssertTrue(store.items.isEmpty)
    }

    func testDropLastAssistantEnablesRetry() throws {
        let url = try temporaryLibraryURL()
        let store = StudioLibraryStore(libraryURL: url)
        let conversationID = UUID()
        store.appendUser(
            conversationID: conversationID, mode: .chat, model: nil, systemPrompt: nil, content: "hi"
        )
        store.appendAssistant(conversationID: conversationID, content: "wrong", exitCode: 0)
        store.dropLastAssistant(conversationID: conversationID)

        XCTAssertEqual(store.items.first?.messages?.map(\.role), [.user])
    }

    func testTruncateRemovesFromMessageAndReturnsUserContent() throws {
        let url = try temporaryLibraryURL()
        let store = StudioLibraryStore(libraryURL: url)
        let conversationID = UUID()
        store.appendUser(conversationID: conversationID, mode: .chat, model: nil, systemPrompt: nil, content: "one")
        store.appendAssistant(conversationID: conversationID, content: "a1", exitCode: 0)
        store.appendUser(conversationID: conversationID, mode: .chat, model: nil, systemPrompt: nil, content: "two")
        store.appendAssistant(conversationID: conversationID, content: "a2", exitCode: 0)

        let messages = try XCTUnwrap(store.items.first?.messages)
        let secondTurnID = try XCTUnwrap(messages.first { $0.content == "two" }?.id)
        let removed = store.truncate(conversationID: conversationID, removingFrom: secondTurnID)

        XCTAssertEqual(removed?.content, "two")
        XCTAssertEqual(store.items.first?.messages?.map(\.content), ["one", "a1"])
    }

    func testAppendUserStoresImageForVisionTurnAndTruncateReturnsIt() throws {
        let url = try temporaryLibraryURL()
        let store = StudioLibraryStore(libraryURL: url)
        let conversationID = UUID()
        store.appendUser(
            conversationID: conversationID, mode: .chat, model: nil, systemPrompt: nil,
            content: "what is this?",
            attachments: StudioTurnAttachments(imagePath: "/tmp/photo.png", audioPath: "/tmp/voice.wav", videoPath: "/tmp/clip.mp4")
        )
        let messageID = try XCTUnwrap(store.items.first?.messages?.first?.id)
        let reloaded = StudioLibraryStore(libraryURL: url)
        XCTAssertEqual(reloaded.items.first?.messages?.first?.videoPath, "/tmp/clip.mp4")
        let branch = try XCTUnwrap(store.branch(conversationID: conversationID, at: messageID, inclusive: true))
        XCTAssertEqual(branch.messages?.first?.audioPath, "/tmp/voice.wav")
        let removed = store.truncate(conversationID: conversationID, removingFrom: messageID)
        XCTAssertEqual(removed?.imagePath, "/tmp/photo.png")
        XCTAssertEqual(removed?.audioPath, "/tmp/voice.wav")
        XCTAssertEqual(removed?.videoPath, "/tmp/clip.mp4")
        XCTAssertEqual(store.items.first { $0.id == conversationID }?.messages?.isEmpty, true)
    }

    func testAssistantTurnsRecordTheModelAndSystemPromptTheyRanWith() throws {
        let url = try temporaryLibraryURL()
        let store = StudioLibraryStore(libraryURL: url)
        let conversationID = UUID()

        store.appendUser(
            conversationID: conversationID, mode: .chat, model: "text-chat-qwen3.6-4b",
            systemPrompt: nil, content: "first"
        )
        store.appendAssistant(
            conversationID: conversationID, content: "a1", exitCode: 0,
            model: "text-chat-qwen3.6-4b", systemPrompt: nil, tokensPerSecond: 41.2
        )
        // The model and system prompt change for the NEXT turn; the earlier turn keeps its own.
        store.appendUser(
            conversationID: conversationID, mode: .chat, model: "text-chat-gemma4-12b-4bit",
            systemPrompt: "Be terse.", content: "second"
        )
        store.appendAssistant(
            conversationID: conversationID, content: "a2", exitCode: 0,
            model: "text-chat-gemma4-12b-4bit", systemPrompt: "Be terse."
        )

        let reloaded = StudioLibraryStore(libraryURL: url)
        let item = try XCTUnwrap(reloaded.items.first)
        let assistants = try XCTUnwrap(item.messages?.filter { $0.role == .assistant })
        XCTAssertEqual(assistants.map(\.model), ["text-chat-qwen3.6-4b", "text-chat-gemma4-12b-4bit"])
        XCTAssertEqual(assistants.map(\.systemPrompt), [nil, "Be terse."])
        XCTAssertEqual(assistants.map(\.tokensPerSecond), [41.2, nil])
        // Thread-level values follow the latest turn for compatibility with retry.
        XCTAssertEqual(item.model, "text-chat-gemma4-12b-4bit")
        XCTAssertEqual(item.systemPrompt, "Be terse.")
        XCTAssertEqual(item.messages?.first?.model, "text-chat-qwen3.6-4b")
    }

    func testFailedTurnKeepsItsReasonAndLogTailAndReasoningPersistsBesideTheReply() throws {
        let url = try temporaryLibraryURL()
        let store = StudioLibraryStore(libraryURL: url)
        let conversationID = UUID()
        store.appendUser(conversationID: conversationID, mode: .chat, model: "m", systemPrompt: nil, content: "first")
        store.appendAssistant(conversationID: conversationID, content: "The answer.", exitCode: 0, reasoning: "Weigh both.")
        store.appendUser(conversationID: conversationID, mode: .chat, model: "m", systemPrompt: nil, content: "second")
        store.appendAssistant(
            conversationID: conversationID, content: "", exitCode: 1,
            failureReason: "Model 'm' is not installed.", logTail: ["mere.run text chat --model m", "error: model 'm' is not installed"]
        )

        let reloaded = StudioLibraryStore(libraryURL: url)
        let item = try XCTUnwrap(reloaded.items.first)
        XCTAssertEqual(item.status, .failed)
        let turns = try XCTUnwrap(item.messages)
        XCTAssertEqual(turns[1].reasoning, "Weigh both.")
        XCTAssertNil(turns[1].failureReason)
        XCTAssertTrue(turns[3].failed)
        XCTAssertEqual(turns[3].content, "")
        XCTAssertEqual(turns[3].failureReason, "Model 'm' is not installed.")
        XCTAssertEqual(turns[3].logTail?.count, 2)

        // Display-only: none of it reaches the next prompt.
        let prompt = ConversationTranscript.render(messages: turns + [StudioMessage(role: .user, content: "third")]).prompt
        XCTAssertFalse(prompt.contains("Weigh both."))
        XCTAssertFalse(prompt.contains("not installed"))

        // A branch after the reasoning turn carries the reasoning along.
        let branch = try XCTUnwrap(store.branch(conversationID: conversationID, at: turns[1].id, inclusive: true))
        XCTAssertEqual(branch.messages?.last?.reasoning, "Weigh both.")
    }

    func testPresetChangeOnAThreadIsRecordedWhenTheNextTurnIsSent() throws {
        let url = try temporaryLibraryURL()
        let store = StudioLibraryStore(libraryURL: url)
        let conversationID = UUID()
        store.appendUser(conversationID: conversationID, mode: .chat, model: nil, systemPrompt: nil, content: "hi")
        store.appendAssistant(conversationID: conversationID, content: "hello", exitCode: 0)
        XCTAssertEqual(store.items.first?.mode, .chat)

        store.appendUser(conversationID: conversationID, mode: .code, model: "text-code-north-mini", systemPrompt: nil, content: "now code")

        let item = try XCTUnwrap(store.items.first)
        XCTAssertEqual(item.mode, .code)
        XCTAssertEqual(item.commandPreview, "mere.run text code")
        XCTAssertEqual(item.messages?.count, 3)
    }

    func testBranchBeforeUserTurnKeepsEarlierTurnsAndLeavesSourceIntact() throws {
        let url = try temporaryLibraryURL()
        let store = StudioLibraryStore(libraryURL: url)
        let conversationID = UUID()
        store.appendUser(conversationID: conversationID, mode: .code, model: "m", systemPrompt: "s", content: "one")
        store.appendAssistant(conversationID: conversationID, content: "a1", exitCode: 0, model: "m", tokensPerSecond: 12)
        store.appendUser(conversationID: conversationID, mode: .code, model: "m", systemPrompt: "s", content: "two")
        store.appendAssistant(conversationID: conversationID, content: "a2", exitCode: 0, model: "m")

        let source = try XCTUnwrap(store.items.first)
        let secondTurnID = try XCTUnwrap(source.messages?.first { $0.content == "two" }?.id)
        let branch = try XCTUnwrap(store.branch(conversationID: conversationID, at: secondTurnID, inclusive: false))

        XCTAssertNotEqual(branch.id, source.id)
        XCTAssertEqual(branch.messages?.map(\.content), ["one", "a1"])
        XCTAssertEqual(branch.mode, .code)
        XCTAssertEqual(branch.model, "m")
        XCTAssertEqual(branch.systemPrompt, "s")
        XCTAssertEqual(branch.messages?.last?.tokensPerSecond, 12)
        XCTAssertEqual(branch.status, .completed)
        // Copies get their own identities so both threads can be edited independently.
        XCTAssertNotEqual(branch.messages?.first?.id, source.messages?.first?.id)

        let reloaded = StudioLibraryStore(libraryURL: url)
        XCTAssertEqual(reloaded.items.count, 2)
        XCTAssertEqual(reloaded.items.first?.id, branch.id)
        let original = try XCTUnwrap(reloaded.items.first { $0.id == conversationID })
        XCTAssertEqual(original.messages?.map(\.content), ["one", "a1", "two", "a2"])
    }

    func testBranchAfterAssistantTurnIncludesThatReply() throws {
        let url = try temporaryLibraryURL()
        let store = StudioLibraryStore(libraryURL: url)
        let conversationID = UUID()
        store.appendUser(conversationID: conversationID, mode: .chat, model: nil, systemPrompt: nil, content: "one")
        store.appendAssistant(conversationID: conversationID, content: "a1", exitCode: 0)
        store.appendUser(conversationID: conversationID, mode: .chat, model: nil, systemPrompt: nil, content: "two")
        store.appendAssistant(conversationID: conversationID, content: "a2", exitCode: 0)

        let firstReplyID = try XCTUnwrap(store.items.first?.messages?.first { $0.content == "a1" }?.id)
        let branch = try XCTUnwrap(store.branch(conversationID: conversationID, at: firstReplyID, inclusive: true))
        XCTAssertEqual(branch.messages?.map(\.content), ["one", "a1"])

        XCTAssertNil(store.branch(conversationID: UUID(), at: firstReplyID, inclusive: true))
        XCTAssertNil(store.branch(conversationID: conversationID, at: UUID(), inclusive: true))
    }

    func testLegacyThreadRowsDecodeWithoutPerTurnFields() throws {
        let url = try temporaryLibraryURL()
        let json = """
        [{"id":"\(UUID().uuidString)","mode":"chat","prompt":"",\
        "createdAt":"2026-01-01T00:00:00Z","updatedAt":"2026-01-01T00:00:00Z",\
        "status":"completed","commandPreview":"mere.run text chat",\
        "messages":[{"id":"\(UUID().uuidString)","role":"user","content":"hi",\
        "createdAt":"2026-01-01T00:00:00Z","failed":false},\
        {"id":"\(UUID().uuidString)","role":"assistant","content":"hello",\
        "createdAt":"2026-01-01T00:00:01Z","failed":false}],"model":"text-chat-gemma4"}]
        """
        try XCTUnwrap(json.data(using: .utf8)).write(to: url)

        let store = StudioLibraryStore(libraryURL: url)
        let item = try XCTUnwrap(store.items.first)
        XCTAssertEqual(item.messages?.count, 2)
        XCTAssertNil(item.messages?.last?.model)
        XCTAssertNil(item.messages?.last?.tokensPerSecond)
        XCTAssertEqual(item.model, "text-chat-gemma4")
    }

    func testLoadKeepsValidRowsWhenOneIsCorrupt() throws {
        let url = try temporaryLibraryURL()
        let good = """
        {"id":"\(UUID().uuidString)","mode":"chat","prompt":"keep me",\
        "createdAt":"2026-01-01T00:00:00Z","updatedAt":"2026-01-01T00:00:00Z",\
        "status":"completed","commandPreview":"mere.run text chat"}
        """
        let bad = #"{"mode":"chat","prompt":"missing required fields"}"#
        let json = "[\(good),\(bad)]"
        try XCTUnwrap(json.data(using: .utf8)).write(to: url)

        let store = StudioLibraryStore(libraryURL: url)
        XCTAssertEqual(store.items.count, 1)
        XCTAssertEqual(store.items.first?.prompt, "keep me")
        XCTAssertEqual(store.preservedRowCount, 1)
        // The file is intact (not moved to corrupt-recovery) since the array itself parsed.
        XCTAssertTrue(FileManager.default.fileExists(atPath: url.path))
    }

    // MARK: - Rows written by another version

    /// A draft written before a field existed loads as a real item with the current default.
    func testOlderDraftRowLoadsWithMissingFieldsDefaulted() throws {
        let url = try temporaryLibraryURL()
        let keepID = UUID()
        var olderDraft = try encodedDraft()
        olderDraft.removeValue(forKey: "musicQuality")
        olderDraft.removeValue(forKey: "seed")
        var olderRow = rowJSON(id: UUID(), mode: "createImage", prompt: "Image with an earlier draft schema")
        olderRow["commandDraft"] = olderDraft
        try writeRows([rowJSON(id: keepID, mode: "chat", prompt: "Keep this conversation"), olderRow], to: url)

        let store = StudioLibraryStore(libraryURL: url)
        XCTAssertEqual(store.items.count, 2)
        XCTAssertEqual(store.preservedRowCount, 0)
        XCTAssertNil(store.preservationNotice)
        let older = try XCTUnwrap(store.items.first { $0.mode == .createImage })
        XCTAssertEqual(older.commandDraft?.musicQuality, CommandDraft().musicQuality)
        XCTAssertEqual(older.commandDraft?.seed, CommandDraft().seed)

        store.markRunning(id: keepID)
        XCTAssertEqual(try persistedRows(at: url).count, 2)
        XCTAssertEqual(try backups(beside: url).count, 0)

        let relaunched = StudioLibraryStore(libraryURL: url)
        XCTAssertEqual(relaunched.items.count, 2)
        XCTAssertEqual(relaunched.items.first { $0.mode == .createImage }?.commandDraft?.musicQuality, CommandDraft().musicQuality)
    }

    /// A key present with the wrong type is not defaulted away: the row is kept but not shown.
    func testDraftWithMismatchedTypeIsPreservedNotReinterpreted() throws {
        var draft = try encodedDraft()
        draft["prompt"] = 42
        var row = rowJSON(id: UUID(), mode: "createImage", prompt: "Draft with a mistyped field")
        row["commandDraft"] = draft
        try assertRowIsPreservedAcrossRewrites(row)
    }

    /// A row a newer build wrote with a mode this build does not know rides along untouched.
    func testFutureModeRowIsPreservedAcrossRewrites() throws {
        try assertRowIsPreservedAcrossRewrites(
            rowJSON(id: UUID(), mode: "futureTemplateDoesNotExist", prompt: "From a newer build")
        )
    }

    /// Relaunch reconciliation rewrites the file on load; the rows it cannot read must survive it.
    func testReconciliationOnLoadKeepsPreservedRows() throws {
        let url = try temporaryLibraryURL()
        let runningID = UUID()
        var running = rowJSON(id: runningID, mode: "chat", prompt: "Was running at quit")
        running["status"] = "running"
        let future = rowJSON(id: UUID(), mode: "futureTemplateDoesNotExist", prompt: "From a newer build")
        try writeRows([running, future], to: url)

        let store = StudioLibraryStore(libraryURL: url)
        XCTAssertEqual(store.items.first { $0.id == runningID }?.status, .interrupted)
        XCTAssertEqual(store.preservedRowCount, 1)

        let persisted = try persistedRows(at: url)
        XCTAssertEqual(persisted.count, 2)
        XCTAssertEqual(persisted.first { $0["id"] as? String == runningID.uuidString }?["status"] as? String, "interrupted")
        XCTAssertTrue(persisted.contains { NSDictionary(dictionary: $0).isEqual(to: future) })
        XCTAssertEqual(try backups(beside: url).count, 1)

        let relaunched = StudioLibraryStore(libraryURL: url)
        XCTAssertEqual(relaunched.items.count, 1)
        XCTAssertEqual(relaunched.preservedRowCount, 1)
    }

    private func assertRowIsPreservedAcrossRewrites(_ row: [String: Any], file: StaticString = #filePath, line: UInt = #line) throws {
        let url = try temporaryLibraryURL()
        let keepID = UUID()
        try writeRows([rowJSON(id: keepID, mode: "chat", prompt: "Keep this conversation"), row], to: url)
        let original = try Data(contentsOf: url)

        let store = StudioLibraryStore(libraryURL: url)
        XCTAssertEqual(store.items.count, 1, file: file, line: line)
        XCTAssertEqual(store.preservedRowCount, 1, file: file, line: line)
        XCTAssertNotNil(store.preservationNotice, file: file, line: line)
        XCTAssertEqual(try backups(beside: url).count, 0, "no rewrite yet, so no backup", file: file, line: line)

        store.markRunning(id: keepID)
        store.setFavorite(id: keepID, isFavorite: true)
        let persisted = try persistedRows(at: url)
        XCTAssertEqual(persisted.count, 2, file: file, line: line)
        XCTAssertTrue(persisted.contains { NSDictionary(dictionary: $0).isEqual(to: row) }, file: file, line: line)
        let backups = try backups(beside: url)
        XCTAssertEqual(backups.count, 1, "one untouched original per launch", file: file, line: line)
        XCTAssertEqual(try Data(contentsOf: XCTUnwrap(backups.first)), original, file: file, line: line)

        let relaunched = StudioLibraryStore(libraryURL: url)
        XCTAssertEqual(relaunched.items.count, 1, file: file, line: line)
        XCTAssertEqual(relaunched.preservedRowCount, 1, file: file, line: line)
        relaunched.setFavorite(id: keepID, isFavorite: false)
        XCTAssertEqual(try persistedRows(at: url).count, 2, "preserved rows are not duplicated", file: file, line: line)
        XCTAssertEqual(StudioLibraryStore(libraryURL: url).preservedRowCount, 1, file: file, line: line)
    }

    private func rowJSON(id: UUID, mode: String, prompt: String) -> [String: Any] {
        [
            "id": id.uuidString, "mode": mode, "prompt": prompt,
            "createdAt": "2026-01-01T00:00:00Z", "updatedAt": "2026-01-01T00:00:00Z",
            "status": "completed", "commandPreview": "mere.run text chat"
        ]
    }

    private func encodedDraft() throws -> [String: Any] {
        try XCTUnwrap(JSONSerialization.jsonObject(with: JSONEncoder.mereRunApp.encode(CommandDraft())) as? [String: Any])
    }

    private func writeRows(_ rows: [[String: Any]], to url: URL) throws {
        try JSONSerialization.data(withJSONObject: rows).write(to: url)
    }

    private func persistedRows(at url: URL) throws -> [[String: Any]] {
        try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [[String: Any]])
    }

    private func backups(beside url: URL) throws -> [URL] {
        try FileManager.default.contentsOfDirectory(at: url.deletingLastPathComponent(), includingPropertiesForKeys: nil)
            .filter { $0.lastPathComponent.hasPrefix("library.preserved-") }
    }

    func testRaycastReceiptImportsPersistsAndDeduplicatesArtifact() throws {
        let libraryURL = try temporaryLibraryURL()
        let artifactURL = libraryURL.deletingLastPathComponent().appendingPathComponent("result.png")
        try Data("image".utf8).write(to: artifactURL)
        let receipt = StudioLibraryImportReceipt(
            version: StudioLibraryImportReceipt.currentVersion,
            id: UUID(),
            source: .raycast,
            kind: .image,
            prompt: "a hand-painted lunar greenhouse",
            artifactPath: artifactURL.path,
            createdAt: Date(timeIntervalSince1970: 1_785_593_400)
        )
        let receiptURL = try writeReceipt(receipt, beside: libraryURL)
        let store = StudioLibraryStore(libraryURL: libraryURL)

        let imported = try store.importReceipt(at: receiptURL)
        let duplicate = try store.importReceipt(at: receiptURL)

        XCTAssertEqual(imported, duplicate)
        XCTAssertEqual(store.items.count, 1)
        XCTAssertEqual(imported.id, receipt.id)
        XCTAssertEqual(imported.mode, .createImage)
        XCTAssertEqual(imported.prompt, receipt.prompt)
        XCTAssertEqual(imported.outputURL, artifactURL.standardizedFileURL)
        XCTAssertEqual(imported.status, .completed)
        XCTAssertEqual(imported.exitCode, 0)
        XCTAssertEqual(imported.templateID, .imageGenerate)
        XCTAssertEqual(imported.source, .raycast)
        XCTAssertEqual(imported.commandPreview, "mere.run image generate")

        let reloaded = StudioLibraryStore(libraryURL: libraryURL)
        XCTAssertEqual(reloaded.items.first?.id, imported.id)
        XCTAssertEqual(reloaded.items.first?.outputURL, imported.outputURL)
        XCTAssertEqual(reloaded.items.first?.source, .raycast)
    }

    func testReceiptRejectsArtifactKindMismatch() throws {
        let libraryURL = try temporaryLibraryURL()
        let artifactURL = libraryURL.deletingLastPathComponent().appendingPathComponent("result.wav")
        try Data("audio".utf8).write(to: artifactURL)
        let receipt = StudioLibraryImportReceipt(
            version: StudioLibraryImportReceipt.currentVersion,
            id: UUID(),
            source: .raycast,
            kind: .image,
            prompt: "this claims to be an image",
            artifactPath: artifactURL.path,
            createdAt: Date()
        )
        let receiptURL = try writeReceipt(receipt, beside: libraryURL)
        let store = StudioLibraryStore(libraryURL: libraryURL)

        XCTAssertThrowsError(try store.importReceipt(at: receiptURL)) { error in
            XCTAssertEqual(error as? StudioLibraryImportError, .artifactKindMismatch("image"))
        }
        XCTAssertTrue(store.items.isEmpty)
    }

    func testReceiptIDCannotReplaceAnotherArtifact() throws {
        let libraryURL = try temporaryLibraryURL()
        let root = libraryURL.deletingLastPathComponent()
        let existingURL = root.appendingPathComponent("existing.png")
        let importedURL = root.appendingPathComponent("imported.png")
        try Data("one".utf8).write(to: existingURL)
        try Data("two".utf8).write(to: importedURL)
        let id = UUID()
        let store = StudioLibraryStore(libraryURL: libraryURL)
        store.upsert(StudioLibraryItem(
            id: id,
            mode: .createImage,
            prompt: "existing",
            inputURL: nil,
            outputURL: existingURL,
            createdAt: Date(),
            updatedAt: Date(),
            status: .completed,
            exitCode: 0,
            commandPreview: "mere.run image generate",
            outputText: nil
        ))
        let receipt = StudioLibraryImportReceipt(
            version: StudioLibraryImportReceipt.currentVersion,
            id: id,
            source: .raycast,
            kind: .image,
            prompt: "collision",
            artifactPath: importedURL.path,
            createdAt: Date()
        )
        let receiptURL = try writeReceipt(receipt, beside: libraryURL)

        XCTAssertThrowsError(try store.importReceipt(at: receiptURL)) { error in
            XCTAssertEqual(error as? StudioLibraryImportError, .receiptIDConflict(id))
        }
        XCTAssertEqual(store.items.count, 1)
        XCTAssertEqual(store.items.first?.outputURL, existingURL)
    }

    func testReceiptRejectsUnsupportedVersionAndEmptyPrompt() throws {
        let libraryURL = try temporaryLibraryURL()
        let artifactURL = libraryURL.deletingLastPathComponent().appendingPathComponent("result.png")
        try Data("image".utf8).write(to: artifactURL)
        let store = StudioLibraryStore(libraryURL: libraryURL)

        for (receipt, expected) in [
            (
                StudioLibraryImportReceipt(
                    version: 99, id: UUID(), source: .raycast, kind: .image,
                    prompt: "valid", artifactPath: artifactURL.path, createdAt: Date()
                ),
                StudioLibraryImportError.unsupportedVersion(99)
            ),
            (
                StudioLibraryImportReceipt(
                    version: 1, id: UUID(), source: .raycast, kind: .image,
                    prompt: "   ", artifactPath: artifactURL.path, createdAt: Date()
                ),
                StudioLibraryImportError.emptyPrompt
            ),
        ] {
            let receiptURL = try writeReceipt(receipt, beside: libraryURL)
            XCTAssertThrowsError(try store.importReceipt(at: receiptURL)) { error in
                XCTAssertEqual(error as? StudioLibraryImportError, expected)
            }
        }
        XCTAssertTrue(store.items.isEmpty)
    }

    func testRaycastJSONContractImportsWithoutSwiftEncoder() throws {
        let libraryURL = try temporaryLibraryURL()
        let artifactURL = libraryURL.deletingLastPathComponent().appendingPathComponent("result.wav")
        try Data("audio".utf8).write(to: artifactURL)
        let id = UUID()
        let json = """
        {
          "version": 1,
          "id": "\(id.uuidString.lowercased())",
          "source": "raycast",
          "kind": "speech",
          "prompt": "Welcome aboard.",
          "artifactPath": "\(artifactURL.path)",
          "createdAt": "2026-08-01T18:30:00Z"
        }
        """
        let receiptURL = libraryURL.deletingLastPathComponent().appendingPathComponent("raycast-contract.json")
        try XCTUnwrap(json.data(using: .utf8)).write(to: receiptURL)

        let imported = try StudioLibraryStore(libraryURL: libraryURL).importReceipt(at: receiptURL)

        XCTAssertEqual(imported.id, id)
        XCTAssertEqual(imported.mode, .speak)
        XCTAssertEqual(imported.templateID, .speechSynthesize)
        XCTAssertEqual(imported.source, .raycast)
    }

    func testReceiptBoundsAndArtifactPathAreEnforced() throws {
        let libraryURL = try temporaryLibraryURL()
        let root = libraryURL.deletingLastPathComponent()
        let oversizedURL = root.appendingPathComponent("oversized.json")
        try Data(repeating: 0x20, count: StudioLibraryImportReceipt.maximumByteCount + 1).write(to: oversizedURL)
        let store = StudioLibraryStore(libraryURL: libraryURL)

        XCTAssertThrowsError(try store.importReceipt(at: oversizedURL)) { error in
            XCTAssertEqual(error as? StudioLibraryImportError, .receiptTooLarge)
        }

        let relativeReceipt = StudioLibraryImportReceipt(
            version: 1,
            id: UUID(),
            source: .raycast,
            kind: .image,
            prompt: "relative output",
            artifactPath: "result.png",
            createdAt: Date()
        )
        let relativeReceiptURL = try writeReceipt(relativeReceipt, beside: libraryURL)
        XCTAssertThrowsError(try store.importReceipt(at: relativeReceiptURL)) { error in
            XCTAssertEqual(error as? StudioLibraryImportError, .artifactPathMustBeAbsolute)
        }
    }

    // MARK: - Favorites

    func testFavoritesSurviveAReloadAndUnstarringLeavesTheKeyOut() throws {
        let url = try temporaryLibraryURL()
        let store = StudioLibraryStore(libraryURL: url)
        let item = makeItem(prompt: "a ceramic coffee mug")
        store.upsert(item)

        store.setFavorite(id: item.id, isFavorite: true)
        XCTAssertTrue(StudioLibraryStore(libraryURL: url).items.first?.isStarred == true)

        store.setFavorite(id: item.id, isFavorite: false)
        let reloaded = StudioLibraryStore(libraryURL: url)
        XCTAssertFalse(reloaded.items.first?.isStarred == true)
        // Unstarred rows keep the shape a build without favorites writes and reads.
        let text = try String(contentsOf: url, encoding: .utf8)
        XCTAssertFalse(text.contains("isFavorite"))
    }

    func testFavoritingAnUnknownRowIsANoOp() throws {
        let store = StudioLibraryStore(libraryURL: try temporaryLibraryURL())
        store.setFavorite(id: UUID(), isFavorite: true)
        XCTAssertTrue(store.items.isEmpty)
    }

    // MARK: - Delete

    func testDeleteMovesEveryArtifactToTheTrashOnlyWhenAsked() throws {
        let url = try temporaryLibraryURL()
        let directory = url.deletingLastPathComponent()
        let primary = directory.appendingPathComponent("mug.png")
        let sidecar = directory.appendingPathComponent("mug.json")
        try Data([0]).write(to: primary)
        try Data([0]).write(to: sidecar)

        var trashed: [URL] = []
        let store = StudioLibraryStore(libraryURL: url, trashItem: { trashed.append($0); return nil })
        var kept = makeItem(prompt: "kept")
        kept.outputURL = primary
        var item = makeItem(prompt: "a ceramic coffee mug")
        item.outputURL = primary
        item.artifactURLs = [primary, sidecar]
        store.upsert(kept)
        store.upsert(item)

        store.delete(ids: [kept.id], trashingFiles: false)
        XCTAssertTrue(trashed.isEmpty, "forgetting a row must not touch its files")

        let failures = store.delete(ids: [item.id], trashingFiles: true)
        XCTAssertTrue(failures.isEmpty)
        XCTAssertEqual(Set(trashed), [primary, sidecar], "the primary output and its sidecars go together")
        XCTAssertTrue(store.items.isEmpty)
    }

    func testDeleteReportsFilesItCouldNotTrashButStillForgetsTheRow() throws {
        let url = try temporaryLibraryURL()
        let file = url.deletingLastPathComponent().appendingPathComponent("locked.png")
        try Data([0]).write(to: file)

        struct TrashFailure: Error {}
        let store = StudioLibraryStore(libraryURL: url, trashItem: { _ in throw TrashFailure() })
        var item = makeItem(prompt: "locked")
        item.outputURL = file
        store.upsert(item)

        let failures = store.delete(ids: [item.id], trashingFiles: true)
        XCTAssertEqual(failures, [file])
        XCTAssertTrue(store.items.isEmpty)
    }

    func testDeleteSkipsFilesThatAreAlreadyGone() throws {
        let url = try temporaryLibraryURL()
        var trashed: [URL] = []
        let store = StudioLibraryStore(libraryURL: url, trashItem: { trashed.append($0); return nil })
        var item = makeItem(prompt: "already gone")
        item.outputURL = url.deletingLastPathComponent().appendingPathComponent("missing.png")
        store.upsert(item)

        XCTAssertTrue(store.delete(ids: [item.id], trashingFiles: true).isEmpty)
        XCTAssertTrue(trashed.isEmpty)
    }

    func testBatchDeleteRemovesEveryNamedRowAndLeavesTheRest() throws {
        let store = StudioLibraryStore(libraryURL: try temporaryLibraryURL())
        let first = makeItem(prompt: "one")
        let second = makeItem(prompt: "two")
        let survivor = makeItem(prompt: "three")
        for row in [first, second, survivor] { store.upsert(row) }

        store.delete(ids: [first.id, second.id], trashingFiles: false)
        XCTAssertEqual(store.items.map(\.prompt), ["three"])
    }

    // MARK: - library.json compatibility

    /// A library.json in exactly the shape shipped before favorites existed. It must keep
    /// decoding, row for row, with `isFavorite` reading as nil.
    func testRowsWrittenBeforeFavoritesStillDecode() throws {
        let url = try temporaryLibraryURL()
        try Self.legacyLibraryFixture.write(to: url, atomically: true, encoding: .utf8)

        let store = StudioLibraryStore(libraryURL: url)

        XCTAssertEqual(store.items.count, 3)
        let image = try XCTUnwrap(store.items.first { $0.prompt == "A lighthouse on a basalt shore at dusk" })
        XCTAssertEqual(image.mode, .createImage)
        XCTAssertEqual(image.templateID, .imageGenerate)
        XCTAssertEqual(image.outputURL?.path, "/Users/example/Library/Application Support/MereRun/App Outputs/imageGenerate-20260101-120000.png")
        XCTAssertEqual(image.artifactURLs?.count, 1)
        XCTAssertEqual(image.status, .completed)
        XCTAssertNil(image.isFavorite)
        XCTAssertFalse(image.isStarred)

        let thread = try XCTUnwrap(store.items.first { $0.isConversation })
        XCTAssertEqual(thread.messages?.count, 2)
        XCTAssertEqual(thread.model, "gemma4-e4b")
        XCTAssertTrue(thread.messages?.allSatisfy { $0.cancelled == nil } == true)
        // Written before turns kept reasoning or a failure's reason and log.
        XCTAssertTrue(thread.messages?.allSatisfy { $0.reasoning == nil && $0.failureReason == nil && $0.logTail == nil } == true)

        let imported = try XCTUnwrap(store.items.first { $0.source == .raycast })
        XCTAssertEqual(imported.customTitle, "Raycast mug")

        // Rewriting must not disturb the rows that were already there.
        store.setFavorite(id: image.id, isFavorite: true)
        let reloaded = StudioLibraryStore(libraryURL: url)
        XCTAssertEqual(reloaded.items.count, 3)
        XCTAssertTrue(reloaded.items.first { $0.id == image.id }?.isStarred == true)
        XCTAssertEqual(reloaded.items.first { $0.isConversation }?.messages?.count, 2)
    }

    /// The reverse direction: a row this build wrote, read by a decoder that does not know the
    /// key, still decodes every field it does know.
    func testFavoriteRowsDecodeWithoutTheNewKey() throws {
        var item = makeItem(prompt: "starred")
        item.isFavorite = true
        let data = try JSONEncoder.mereRunApp.encode([item])

        struct LegacyRow: Decodable {
            let id: UUID
            let mode: String
            let prompt: String
            let status: String
        }
        let rows = try JSONDecoder.mereRunApp.decode([LegacyRow].self, from: data)
        XCTAssertEqual(rows.count, 1)
        XCTAssertEqual(rows.first?.prompt, "starred")
        XCTAssertEqual(rows.first?.mode, "createImage")
        XCTAssertEqual(rows.first?.status, "completed")
    }

    private static let legacyLibraryFixture = """
    [
      {
        "artifactURLs" : [
          "file:///Users/example/Library/Application%20Support/MereRun/App%20Outputs/imageGenerate-20260101-120000.png"
        ],
        "commandPreview" : "mere.run image generate --model image-zimage-nano",
        "createdAt" : "2026-01-01T12:00:00Z",
        "exitCode" : 0,
        "id" : "6C4F2B22-2C1B-4B3E-9A61-9C2E1F5B7A01",
        "mode" : "createImage",
        "outputURL" : "file:///Users/example/Library/Application%20Support/MereRun/App%20Outputs/imageGenerate-20260101-120000.png",
        "prompt" : "A lighthouse on a basalt shore at dusk",
        "status" : "completed",
        "templateID" : "imageGenerate",
        "updatedAt" : "2026-01-01T12:00:04Z"
      },
      {
        "commandPreview" : "mere.run text chat --model gemma4-e4b",
        "createdAt" : "2026-01-01T11:00:00Z",
        "exitCode" : 0,
        "id" : "6C4F2B22-2C1B-4B3E-9A61-9C2E1F5B7A02",
        "messages" : [
          {
            "content" : "Explain a Fresnel lens.",
            "createdAt" : "2026-01-01T11:00:00Z",
            "failed" : false,
            "id" : "6C4F2B22-2C1B-4B3E-9A61-9C2E1F5B7A03",
            "role" : "user"
          },
          {
            "content" : "It folds a thick lens into rings.",
            "createdAt" : "2026-01-01T11:00:09Z",
            "failed" : false,
            "id" : "6C4F2B22-2C1B-4B3E-9A61-9C2E1F5B7A04",
            "model" : "gemma4-e4b",
            "role" : "assistant"
          }
        ],
        "mode" : "chat",
        "model" : "gemma4-e4b",
        "prompt" : "",
        "status" : "completed",
        "updatedAt" : "2026-01-01T11:00:09Z"
      },
      {
        "commandPreview" : "mere.run image generate",
        "createdAt" : "2026-01-01T10:00:00Z",
        "customTitle" : "Raycast mug",
        "exitCode" : 0,
        "id" : "6C4F2B22-2C1B-4B3E-9A61-9C2E1F5B7A05",
        "mode" : "createImage",
        "outputURL" : "file:///Users/example/Pictures/mug.png",
        "prompt" : "a ceramic coffee mug",
        "source" : "raycast",
        "status" : "completed",
        "templateID" : "imageGenerate",
        "updatedAt" : "2026-01-01T10:00:03Z"
      }
    ]
    """

    private func makeItem(prompt: String) -> StudioLibraryItem {
        StudioLibraryItem(
            id: UUID(),
            mode: .createImage,
            prompt: prompt,
            inputURL: nil,
            outputURL: nil,
            createdAt: Date(),
            updatedAt: Date(),
            status: .completed,
            exitCode: 0,
            commandPreview: "mere.run image generate",
            outputText: nil,
            templateID: .imageGenerate
        )
    }

    private func writeReceipt(_ receipt: StudioLibraryImportReceipt, beside libraryURL: URL) throws -> URL {
        let receiptURL = libraryURL.deletingLastPathComponent()
            .appendingPathComponent("receipt-\(UUID().uuidString).json")
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        try encoder.encode(receipt).write(to: receiptURL)
        return receiptURL
    }

    private func temporaryLibraryURL() throws -> URL {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("mere-run-app-tests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        return root.appendingPathComponent("library.json")
    }
}
