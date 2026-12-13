import Combine
import Foundation

/// Where the page sends completions: the local server's endpoint and its key.
package struct StudioWritingEndpoint: Equatable, Sendable {
    package let completionsURL: URL
    package let authorization: String?

    package init(completionsURL: URL, authorization: String?) {
        self.completionsURL = completionsURL
        self.authorization = authorization
    }
}

/// One open document: the tree, the batch being generated, navigation, and undo. Every change
/// is saved; tokens arriving during a batch are saved once it finishes.
@MainActor
package final class StudioWritingSession: ObservableObject {
    @Published package private(set) var document: StudioWritingDocument
    /// The passages the running batch is filling, or empty when nothing is generating.
    @Published package private(set) var generatingIDs: [UUID] = []
    @Published package var lastError: String?

    package var id: UUID { document.id }
    package var isGenerating: Bool { !generatingIDs.isEmpty }
    /// The window's undo manager while the page is visible.
    package weak var undoManager: UndoManager?

    private let store: StudioWritingStore
    private let client: any StudioCompletionStreaming
    private let endpoint: () -> StudioWritingEndpoint
    private var generation: Task<Void, Never>?

    package init(document: StudioWritingDocument, store: StudioWritingStore, client: any StudioCompletionStreaming,
                 endpoint: @escaping () -> StudioWritingEndpoint) {
        self.document = document
        self.store = store
        self.client = client
        self.endpoint = endpoint
    }

    // MARK: Reading

    package var current: StudioWritingNode { document[document.currentID] ?? document.root }
    package var branches: [StudioWritingNode] { document.children(of: document.currentID) }
    package var selectedBranch: StudioWritingNode? { document.selectedChild(of: document.currentID) }

    // MARK: Generating

    /// Starts a batch of continuations after the current passage, replacing none of its branches.
    package func generate() {
        generate(after: document.currentID)
    }

    package func generate(after parent: UUID) {
        guard !isGenerating else { return }
        let prompt = document.prompt(through: parent)
        guard !prompt.isEmpty else {
            lastError = "Write an opening for the model to continue."
            return
        }
        lastError = nil
        let request = StudioCompletionRequest(model: document.modelID, prompt: prompt, sampling: document.sampling)
        let ids = mutate("Generate") { $0.addContinuations(under: parent, count: request.n) }
        generatingIDs = ids
        let target = endpoint()
        let stream = client.stream(request, url: target.completionsURL, authorization: target.authorization)
        generation = Task { [weak self] in
            do {
                for try await event in stream {
                    guard let self else { return }
                    self.apply(event, to: ids)
                }
            } catch {
                self?.lastError = error.localizedDescription
            }
            self?.finishGeneration(ids)
        }
    }

    /// Stops the batch. Text already streamed stays; empty branches are removed.
    package func stop() {
        generation?.cancel()
    }

    private func apply(_ event: StudioCompletionEvent, to ids: [UUID]) {
        switch event {
        case .token(let choice, let token):
            guard ids.indices.contains(choice) else { return }
            document.append(token, to: ids[choice])
        case .finished(let choice, let reason):
            guard ids.indices.contains(choice) else { return }
            document.finish(ids[choice], reason: reason)
        }
    }

    private func finishGeneration(_ ids: [UUID]) {
        generation = nil
        generatingIDs = []
        // A stopped batch, or a fork stop before the first word, leaves nothing to read.
        for id in ids where document[id]?.text.isEmpty == true {
            document.deleteSubtree(id)
        }
        save()
    }

    // MARK: Writing

    /// Adds the writer's text at the end of the path and moves there.
    package func write(_ text: String) {
        guard !text.isEmpty else { return }
        mutate("Typing") { document in
            let id = document.appendWriting(text, after: document.currentID)
            document.move(to: id)
        }
    }

    /// Replaces a passage; passages that others continue get an edited sibling instead.
    package func edit(_ id: UUID, text: String) {
        guard document[id]?.text != text else { return }
        mutate("Edit Passage") { document in
            let edited = document.edit(id, text: text)
            if document.currentID == id || !document.isDescendant(document.currentID, of: edited) {
                document.move(to: edited)
            }
        }
    }

    /// Branches at a generated word: the model's alternative replaces it, and a new batch
    /// continues from there.
    package func fork(_ id: UUID, at index: Int, with alternative: StudioWritingAlternative, continuing: Bool = true) {
        guard !isGenerating else { return }
        let branch = mutate("Fork") { $0.fork(id, at: index, with: alternative) }
        if continuing, branch != nil { generate() }
    }

    package func setSampling(_ sampling: StudioWritingSampling) {
        guard sampling != document.sampling else { return }
        document.sampling = sampling
        save()
    }

    package func rename(_ title: String) {
        let trimmed = title.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, trimmed != document.title else { return }
        mutate("Rename") { $0.title = trimmed }
    }

    package func toggleBookmark(_ id: UUID? = nil) {
        let target = id ?? document.currentID
        mutate(document[target]?.bookmarked == true ? "Remove Bookmark" : "Bookmark") { $0.toggleBookmark(target) }
    }

    package func delete(_ id: UUID) {
        guard !generatingIDs.contains(where: { document.isDescendant($0, of: id) }) else { return }
        mutate("Delete Branch") { $0.deleteSubtree(id) }
    }

    // MARK: Navigation

    package func move(to id: UUID) {
        document.move(to: id)
        save()
    }

    /// Selects a branch of the current passage for the preview, without moving into it.
    package func select(branch id: UUID) {
        document.select(child: id)
        save()
    }

    /// Selects the next or previous branch under the current passage, wrapping around.
    package func selectBranch(offset: Int) {
        let children = branches
        guard !children.isEmpty else { return }
        let index = selectedBranch.flatMap { selected in children.firstIndex { $0.id == selected.id } } ?? 0
        let next = (index + offset % children.count + children.count) % children.count
        document.select(child: children[next].id)
        save()
    }

    /// Steps into the selected branch, or the branch at `index`.
    package func enterBranch(_ index: Int? = nil) {
        let children = branches
        let target = index.flatMap { children.indices.contains($0) ? children[$0] : nil } ?? selectedBranch
        guard let target else { return }
        move(to: target.id)
    }

    package func goToParent() {
        guard let parent = current.parentID else { return }
        move(to: parent)
    }

    /// Moves between siblings of the current passage.
    package func selectSibling(offset: Int) {
        guard let parent = current.parentID else { return }
        let siblings = document.children(of: parent)
        guard let index = siblings.firstIndex(where: { $0.id == document.currentID }), siblings.count > 1 else { return }
        move(to: siblings[(index + offset % siblings.count + siblings.count) % siblings.count].id)
    }

    // MARK: Saving and undo

    package func save() {
        do {
            try store.save(document)
        } catch {
            lastError = "Could not save \(document.title): \(error.localizedDescription)"
        }
    }

    /// Applies a change, saves it, and registers its inverse with the window's undo manager.
    @discardableResult
    private func mutate<Result>(_ name: String, _ change: (inout StudioWritingDocument) -> Result) -> Result {
        let before = document
        let result = change(&document)
        save()
        register(before, name: name)
        return result
    }

    private func register(_ previous: StudioWritingDocument, name: String) {
        guard let undoManager else { return }
        undoManager.registerUndo(withTarget: self) { session in
            MainActor.assumeIsolated { session.restore(previous, name: name) }
        }
        undoManager.setActionName(name)
    }

    private func restore(_ snapshot: StudioWritingDocument, name: String) {
        guard !isGenerating else { return }
        let replaced = document
        document = snapshot
        save()
        register(replaced, name: name)
    }
}
