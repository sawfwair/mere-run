@testable import StudioKit
import XCTest

final class StudioWritingTreeTests: XCTestCase {
    private let start = Date(timeIntervalSince1970: 1_000)

    private func token(_ text: String, id: Int, logprob: Double = -0.1) -> StudioWritingToken {
        StudioWritingToken(tokenID: id, text: text, logprob: logprob, entropy: 1,
                           alternatives: [StudioWritingAlternative(tokenID: id, text: text, logprob: logprob),
                                          StudioWritingAlternative(tokenID: id + 100, text: " other", logprob: -2)])
    }

    /// The opening "Once upon a time" with one generated passage " there lived a fox." under it.
    private func story() -> (StudioWritingDocument, UUID) {
        var document = StudioWritingDocument(title: "Fox", opening: "Once upon a time", now: start)
        let ids = document.addContinuations(under: document.rootID, count: 2, now: start)
        for (index, text) in [" there", " lived", " a", " fox."].enumerated() {
            document.append(token(text, id: index + 1), to: ids[0])
        }
        document.append(token(" never", id: 9), to: ids[1])
        document.finish(ids[0], reason: "stop")
        return (document, ids[0])
    }

    func testPromptIsThePathFromTheRoot() {
        var (document, branch) = story()
        XCTAssertEqual(document.children(of: document.rootID).map(\.text), [" there lived a fox.", " never"])
        XCTAssertEqual(document.selectedChild(of: document.rootID)?.id, branch)
        document.move(to: branch)
        XCTAssertEqual(document.currentText, "Once upon a time there lived a fox.")
        XCTAssertEqual(document.prompt(through: branch), document.currentText)
        XCTAssertEqual(document.depth, 1)
    }

    func testWritingGrowsAChildlessPassageAndOtherwiseAddsOne() {
        var document = StudioWritingDocument(opening: "A", now: start)
        XCTAssertEqual(document.appendWriting("B", after: document.rootID, now: start), document.rootID)
        XCTAssertEqual(document.root.text, "AB")
        let (story, branch) = story()
        document = story
        let added = document.appendWriting(" Then", after: branch, now: start)
        XCTAssertNotEqual(added, branch)
        XCTAssertEqual(document[added]?.parentID, branch)
        XCTAssertEqual(document[added]?.origin, .user)
    }

    func testEditingAContinuedPassageKeepsTheOriginal() {
        var (document, branch) = story()
        let child = document.appendWriting(" Then", after: branch, now: start)
        let edited = document.edit(branch, text: " there lived a cat.", now: start)
        XCTAssertNotEqual(edited, branch)
        XCTAssertEqual(document[branch]?.text, " there lived a fox.")
        XCTAssertEqual(document[child]?.parentID, branch)
        XCTAssertEqual(document[edited]?.parentID, document.rootID)
        XCTAssertEqual(document.selectedChild(of: document.rootID)?.id, edited)
        XCTAssertEqual(document.edit(document.rootID, text: "Long ago", now: start), document.rootID)
        XCTAssertEqual(document.root.text, "Long ago")
    }

    func testForkSplitsAtTheWordAndKeepsWhatFollowed() throws {
        var (document, branch) = story()
        let child = document.appendWriting(" The end.", after: branch, now: start)
        let alternative = StudioWritingAlternative(tokenID: 42, text: " an", logprob: -1.5)
        let fork = try XCTUnwrap(document.fork(branch, at: 2, with: alternative, now: start))
        let prefix = try XCTUnwrap(document[fork]?.parentID)
        XCTAssertEqual(document[prefix]?.text, " there lived")
        XCTAssertEqual(document[prefix]?.parentID, document.rootID)
        XCTAssertEqual(document[branch]?.text, " a fox.")
        XCTAssertEqual(document[branch]?.parentID, prefix)
        XCTAssertEqual(document[child]?.parentID, branch)
        XCTAssertEqual(document.currentID, fork)
        XCTAssertEqual(document.currentText, "Once upon a time there lived an")
        XCTAssertEqual(document.selectedChild(of: document.rootID)?.id, prefix)
        // Forking at the first word branches beside the passage instead of splitting it.
        let first = try XCTUnwrap(document.fork(prefix, at: 0, with: alternative, now: start))
        XCTAssertEqual(document[first]?.parentID, document.rootID)
    }

    func testDeletingASubtreeMovesThePathUp() {
        var (document, branch) = story()
        let child = document.appendWriting(" More.", after: branch, now: start)
        document.move(to: child)
        document.deleteSubtree(branch, now: start)
        XCTAssertNil(document[branch])
        XCTAssertNil(document[child])
        XCTAssertEqual(document.currentID, document.rootID)
        XCTAssertEqual(document.selectedChild(of: document.rootID)?.text, " never")
        document.deleteSubtree(document.rootID, now: start)
        XCTAssertNotNil(document[document.rootID])
    }

    func testDocumentsRoundTripThroughJSON() throws {
        var (document, branch) = story()
        document.toggleBookmark(branch, now: start)
        document.move(to: branch)
        document.sampling.stopMode = .fork
        document.sampling.loopPasses = 2
        let data = try StudioWritingStore.encoder.encode(document)
        let decoded = try StudioWritingStore.decoder.decode(StudioWritingDocument.self, from: data)
        XCTAssertEqual(decoded, document)
        XCTAssertEqual(decoded.bookmarks.map(\.id), [branch])
        let newer = String(decoding: data, as: UTF8.self).replacingOccurrences(of: "\"version\" : 1", with: "\"version\" : 99")
        XCTAssertThrowsError(try StudioWritingStore.decoder.decode(StudioWritingDocument.self, from: Data(newer.utf8)))
    }

    func testDraftLayoutTintsUnlikelyAndLoopChangedWords() {
        var (document, branch) = story()
        document.move(to: branch)
        let preview = document.appendWriting(" Later.", after: branch, now: start)
        document.move(to: branch)
        let segments = StudioWritingDraftLayout.segments(document, highlight: .odds, preview: document[preview])
        XCTAssertEqual(segments.map(\.text), ["Once upon a time", " there", " lived", " a", " fox.", " Later."])
        XCTAssertEqual(segments.first?.kind, .writing)
        XCTAssertEqual(segments[2].kind, .token(index: 1))
        XCTAssertEqual(segments.last?.kind, .preview)
        XCTAssertEqual(segments[1].emphasis, 0, "a 90% word stays plain")
        let rare = token(" rare", id: 8, logprob: log(0.35))
        XCTAssertEqual(StudioWritingDraftLayout.emphasis(rare, highlight: .odds), 0.5, accuracy: 1e-9)
        XCTAssertEqual(StudioWritingDraftLayout.segments(document, highlight: .none, preview: nil).map(\.emphasis).max(), 0)

        var changed = token(" a", id: 3)
        changed.passes = [StudioWritingPassView(pass: 1, logprob: -3, entropy: 2,
                                                alternatives: [StudioWritingAlternative(tokenID: 7, text: " the", logprob: -0.5)])]
        XCTAssertTrue(changed.loopChangedChoice)
        XCTAssertEqual(StudioWritingDraftLayout.emphasis(changed, highlight: .loops), 1)
        changed.passes?[0].alternatives = [StudioWritingAlternative(tokenID: 3, text: " a", logprob: -1)]
        XCTAssertFalse(changed.loopChangedChoice)
        XCTAssertEqual(StudioWritingDraftLayout.emphasis(changed, highlight: .loops), (exp(-0.1) - exp(-3)) * 0.6, accuracy: 1e-9)
    }

    func testLabels() {
        XCTAssertEqual(StudioWritingLabel.excerpt("one\ntwo", limit: 80), "one two")
        XCTAssertEqual(StudioWritingLabel.excerpt(String(repeating: "a", count: 10), limit: 5), "aaaa\u{2026}")
        let (document, branch) = story()
        XCTAssertEqual(StudioWritingLabel.confidence(document[branch]!), Int((exp(-0.1) * 100).rounded()))
        XCTAssertNil(StudioWritingLabel.confidence(document.root))
    }

    func testReadiness() {
        let id = StudioWritingDocument.defaultModelID
        XCTAssertEqual(StudioWritingReadiness.evaluate(modelID: id, installed: false, serverStarting: false,
                                                       serverReachable: true, servedModelIDs: [id]), .notInstalled)
        XCTAssertEqual(StudioWritingReadiness.evaluate(modelID: id, installed: nil, serverStarting: false,
                                                       serverReachable: false, servedModelIDs: nil), .serverStopped)
        XCTAssertEqual(StudioWritingReadiness.evaluate(modelID: id, installed: true, serverStarting: true,
                                                       serverReachable: false, servedModelIDs: nil), .serverStarting)
        XCTAssertEqual(StudioWritingReadiness.evaluate(modelID: id, installed: true, serverStarting: false,
                                                       serverReachable: true, servedModelIDs: ["other"]), .modelUnavailable)
        XCTAssertEqual(StudioWritingReadiness.evaluate(modelID: id, installed: true, serverStarting: false,
                                                       serverReachable: true, servedModelIDs: nil), .ready)
        XCTAssertNil(StudioWritingReadiness.ready.message)
    }
}

final class StudioCompletionStreamTests: XCTestCase {
    func testRequestCarriesTheSamplingAndBranchingOptions() throws {
        var sampling = StudioWritingSampling()
        sampling.branches = 3
        sampling.stopMode = .fork
        sampling.loopPasses = 2
        sampling.recordsPasses = true
        struct Body: Decodable {
            let n: Int
            let stream: Bool
            let logprobs: Int
            let mere_stop_mode: String
            let mere_loop_passes: Int?
            let mere_pass_logprobs: Int?
        }
        func body(_ sampling: StudioWritingSampling) throws -> Body {
            try JSONDecoder().decode(Body.self, from: JSONEncoder().encode(
                StudioCompletionRequest(model: "m", prompt: "Once", sampling: sampling)))
        }
        let json = try body(sampling)
        XCTAssertEqual(json.n, 3)
        XCTAssertTrue(json.stream)
        XCTAssertEqual(json.mere_stop_mode, "fork")
        XCTAssertEqual(json.mere_loop_passes, 2)
        XCTAssertEqual(json.mere_pass_logprobs, StudioCompletionRequest.passAlternatives)
        XCTAssertEqual(json.logprobs, StudioCompletionRequest.alternatives)
        sampling.recordsPasses = false
        sampling.loopPasses = nil
        let plain = try body(sampling)
        XCTAssertNil(plain.mere_pass_logprobs)
        XCTAssertNil(plain.mere_loop_passes)
    }

    func testParsesTokensPassesFinishAndEnd() throws {
        let token = """
        data: {"choices":[{"index":1,"text":" fox","logprobs":{"tokens":[" fox"],"token_logprobs":[-0.2],"top_logprobs":[],"text_offset":[0],
        "mere_tokens":[{"token_id":5,"text":" fox","logprob":-0.2,"entropy":1.5,"top_logprobs":[{"token_id":5,"token":" fox","logprob":-0.2}],
        "passes":[{"pass":1,"logprob":-1,"entropy":2,"top_logprobs":[{"token_id":6,"token":" cat","logprob":-0.4}]}]}]}}]}
        """.replacingOccurrences(of: "\n", with: "")
        let events = try XCTUnwrap(StudioCompletionStreamParser.events(fromLine: token))
        guard case .token(let choice, let parsed) = try XCTUnwrap(events.first) else { return XCTFail("\(events)") }
        XCTAssertEqual(choice, 1)
        XCTAssertEqual(parsed.text, " fox")
        XCTAssertEqual(parsed.alternatives.first?.text, " fox")
        XCTAssertEqual(parsed.passes?.first?.favorite?.text, " cat")
        XCTAssertTrue(parsed.loopChangedChoice)
        XCTAssertEqual(try StudioCompletionStreamParser.events(fromLine: #"data: {"choices":[{"index":0,"text":"","finish_reason":"length"}]}"#),
                       [.finished(choice: 0, reason: "length")])
        XCTAssertEqual(try StudioCompletionStreamParser.events(fromLine: ": keep-alive"), [])
        XCTAssertNil(try StudioCompletionStreamParser.events(fromLine: "data: [DONE]"))
        XCTAssertThrowsError(try StudioCompletionStreamParser.events(fromLine: #"data: {"error":{"message":"n must be between 1 and 8"}}"#)) {
            XCTAssertEqual($0.localizedDescription, "n must be between 1 and 8")
        }
        XCTAssertEqual(StudioCompletionStreamParser.message(fromErrorBody: Data(#"{"error":{"message":"bad"}}"#.utf8), status: 400), "bad")
        XCTAssertEqual(StudioCompletionStreamParser.message(fromErrorBody: Data(), status: 502),
                       "The local server answered with HTTP 502.")
    }
}

/// Replays fixed events for every request and records what was asked.
private final class ScriptedCompletions: StudioCompletionStreaming, @unchecked Sendable {
    var events: [StudioCompletionEvent]
    var failure: Error?
    private(set) var requests: [StudioCompletionRequest] = []

    init(events: [StudioCompletionEvent], failure: Error? = nil) {
        self.events = events
        self.failure = failure
    }

    func stream(_ request: StudioCompletionRequest, url: URL, authorization: String?) -> AsyncThrowingStream<StudioCompletionEvent, Error> {
        requests.append(request)
        let events = events, failure = failure
        return AsyncThrowingStream { continuation in
            for event in events { continuation.yield(event) }
            continuation.finish(throwing: failure)
        }
    }
}

@MainActor
final class StudioWritingSessionTests: XCTestCase {
    private func makeSession(_ client: ScriptedCompletions, opening: String = "Once") throws -> (StudioWritingSession, StudioWritingStore) {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("Writing-\(UUID().uuidString)")
        addTeardownBlock { try? FileManager.default.removeItem(at: directory) }
        let store = StudioWritingStore(directory: directory, trashItem: { try FileManager.default.removeItem(at: $0) })
        var document = StudioWritingDocument(title: "Test", opening: opening)
        document.sampling.branches = 2
        let session = StudioWritingSession(document: document, store: store, client: client) {
            StudioWritingEndpoint(completionsURL: URL(string: "http://127.0.0.1:8080/v1/completions")!, authorization: nil)
        }
        return (session, store)
    }

    private func waitForBatch(_ session: StudioWritingSession) async {
        while session.isGenerating { await Task.yield() }
    }

    func testGenerateFillsBranchesSavesAndDropsEmptyOnes() async throws {
        let client = ScriptedCompletions(events: [
            .token(choice: 0, StudioWritingToken(tokenID: 1, text: " upon")),
            .token(choice: 0, StudioWritingToken(tokenID: 2, text: " a time")),
            .finished(choice: 0, reason: "stop"),
        ])
        let (session, store) = try makeSession(client)
        session.generate()
        XCTAssertTrue(session.isGenerating)
        await waitForBatch(session)
        XCTAssertEqual(client.requests.first?.prompt, "Once")
        XCTAssertEqual(client.requests.first?.n, 2)
        XCTAssertEqual(session.branches.map(\.text), [" upon a time"])
        XCTAssertEqual(session.branches.first?.finishReason, "stop")
        XCTAssertEqual(try store.load(session.document.id), session.document)
        XCTAssertEqual(store.summaries.map(\.id), [session.document.id])
    }

    func testFailuresAreReportedAndKeepStreamedText() async throws {
        let client = ScriptedCompletions(events: [.token(choice: 1, StudioWritingToken(tokenID: 1, text: " up"))],
                                         failure: StudioCompletionError("The local server is not running."))
        let (session, _) = try makeSession(client)
        session.generate()
        await waitForBatch(session)
        XCTAssertEqual(session.lastError, "The local server is not running.")
        XCTAssertEqual(session.branches.map(\.text), [" up"])
    }

    func testEmptyDraftsDoNotGenerate() throws {
        let client = ScriptedCompletions(events: [])
        let (session, _) = try makeSession(client, opening: "")
        session.generate()
        XCTAssertFalse(session.isGenerating)
        XCTAssertNotNil(session.lastError)
        XCTAssertTrue(client.requests.isEmpty)
    }

    func testNavigationWrapsAndRemembersTheChoice() async throws {
        let client = ScriptedCompletions(events: [
            .token(choice: 0, StudioWritingToken(tokenID: 1, text: " A")),
            .token(choice: 1, StudioWritingToken(tokenID: 2, text: " B")),
        ])
        let (session, _) = try makeSession(client)
        session.generate()
        await waitForBatch(session)
        XCTAssertEqual(session.selectedBranch?.text, " A")
        session.selectBranch(offset: -1)
        XCTAssertEqual(session.selectedBranch?.text, " B")
        session.enterBranch()
        XCTAssertEqual(session.document.currentText, "Once B")
        session.selectSibling(offset: 1)
        XCTAssertEqual(session.document.currentText, "Once A")
        session.goToParent()
        XCTAssertEqual(session.selectedBranch?.text, " A")
        session.enterBranch(1)
        XCTAssertEqual(session.document.currentText, "Once B")
    }

    func testUndoRestoresTheTreeAndRedoReappliesIt() throws {
        let (session, _) = try makeSession(ScriptedCompletions(events: []))
        let undo = UndoManager()
        undo.groupsByEvent = false
        session.undoManager = undo
        undo.beginUndoGrouping()
        session.write(" there was")
        undo.endUndoGrouping()
        XCTAssertEqual(session.document.currentText, "Once there was")
        XCTAssertEqual(undo.undoActionName, "Typing")
        undo.undo()
        XCTAssertEqual(session.document.currentText, "Once")
        undo.redo()
        XCTAssertEqual(session.document.currentText, "Once there was")
    }

    func testForkStartsANewBatchFromTheAlternative() async throws {
        let client = ScriptedCompletions(events: [
            .token(choice: 0, StudioWritingToken(tokenID: 1, text: " upon")),
            .token(choice: 0, StudioWritingToken(tokenID: 2, text: " a")),
        ])
        let (session, _) = try makeSession(client)
        session.generate()
        await waitForBatch(session)
        let branch = try XCTUnwrap(session.branches.first)
        session.fork(branch.id, at: 1, with: StudioWritingAlternative(tokenID: 9, text: " the", logprob: -1))
        XCTAssertEqual(client.requests.last?.prompt, "Once upon the")
        await waitForBatch(session)
        XCTAssertEqual(session.document.currentText, "Once upon the")
        XCTAssertEqual(session.branches.first?.text, " upon a")
    }
}

/// Drives the page's session against a running `api serve` with Mini Base installed, when
/// `MERERUN_STUDIO_WRITE_SERVER` names its base URL (for example `http://127.0.0.1:8080`).
@MainActor
final class StudioWritingLiveServerTests: XCTestCase {
    func testBranchForkAndLoopPassesAgainstTheServer() async throws {
        guard let base = ProcessInfo.processInfo.environment["MERERUN_STUDIO_WRITE_SERVER"].flatMap(URL.init(string:)) else {
            throw XCTSkip("Set MERERUN_STUDIO_WRITE_SERVER to a server with Inkling 2 Mini Base installed.")
        }
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("Writing-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: directory) }
        var document = StudioWritingDocument(title: "Live", opening: "The lighthouse keeper climbed the stairs")
        document.sampling.branches = 3
        document.sampling.maxTokens = 24
        document.sampling.recordsPasses = true
        let session = StudioWritingSession(document: document, store: StudioWritingStore(directory: directory),
                                           client: StudioCompletionClient()) {
            StudioWritingEndpoint(completionsURL: base.appendingPathComponent("v1/completions"), authorization: nil)
        }
        session.generate()
        while session.isGenerating { try await Task.sleep(for: .milliseconds(50)) }
        XCTAssertNil(session.lastError)
        XCTAssertEqual(session.branches.count, 3)
        let branch = try XCTUnwrap(session.branches.first)
        let tokens = try XCTUnwrap(branch.tokens)
        XCTAssertEqual(tokens.map(\.text).joined(), branch.text)
        XCTAssertTrue(tokens.allSatisfy { !$0.alternatives.isEmpty && $0.passes?.count == 2 })
        XCTAssertNotNil(branch.finishReason)

        let index = min(2, tokens.count - 1)
        let alternative = try XCTUnwrap(tokens[index].alternatives.first { $0.tokenID != tokens[index].tokenID })
        session.fork(branch.id, at: index, with: alternative)
        while session.isGenerating { try await Task.sleep(for: .milliseconds(50)) }
        XCTAssertNil(session.lastError)
        XCTAssertTrue(session.document.currentText.hasSuffix(alternative.text))
        XCTAssertEqual(session.branches.count, 3)
    }
}
