import Foundation

/// Reading and reshaping the tree. Every change keeps earlier paths: edits and forks add
/// passages beside the old ones rather than rewriting them.
extension StudioWritingDocument {
    /// Passages from the root to `id`, root first.
    package func path(to id: UUID) -> [StudioWritingNode] {
        var path: [StudioWritingNode] = []
        var next: UUID? = id
        while let current = next, let node = nodes[current] {
            path.append(node)
            next = node.parentID
        }
        return path.reversed()
    }

    package var currentPath: [StudioWritingNode] { path(to: currentID) }

    /// The text a continuation of `id` is written after: every passage from the root through it.
    package func prompt(through id: UUID) -> String {
        path(to: id).map(\.text).joined()
    }

    /// Children oldest first, which is the order they were generated in.
    package func children(of id: UUID) -> [StudioWritingNode] {
        nodes.values.filter { $0.parentID == id }.sorted { ($0.createdAt, $0.id.uuidString) < ($1.createdAt, $1.id.uuidString) }
    }

    /// The selected branch under `id`: the one chosen last, or the first.
    package func selectedChild(of id: UUID) -> StudioWritingNode? {
        let children = children(of: id)
        if let selected = selectedChildIDs[id], let child = children.first(where: { $0.id == selected }) { return child }
        return children.first
    }

    /// Whether `id` is `ancestor` or lies below it.
    package func isDescendant(_ id: UUID, of ancestor: UUID) -> Bool {
        path(to: id).contains { $0.id == ancestor }
    }

    /// Every passage below `id`, not including it.
    package func descendants(of id: UUID) -> [UUID] {
        var result: [UUID] = []
        var queue = children(of: id).map(\.id)
        while let next = queue.first {
            queue.removeFirst()
            result.append(next)
            queue += children(of: next).map(\.id)
        }
        return result
    }

    /// The deepest level below the root.
    package var depth: Int {
        nodes.keys.map { path(to: $0).count - 1 }.max() ?? 0
    }

    package var bookmarks: [StudioWritingNode] {
        nodes.values.filter(\.bookmarked).sorted { $0.createdAt < $1.createdAt }
    }

    // MARK: Changes

    /// Adds `count` empty model passages under `parent` for a batch to fill, and selects the first.
    @discardableResult
    package mutating func addContinuations(under parent: UUID, count: Int, now: Date = Date()) -> [UUID] {
        let ids = (0..<count).map { index in
            // Distinct times keep the batch in index order.
            let node = StudioWritingNode(parentID: parent, text: "", origin: .model, tokens: [],
                                         createdAt: now.addingTimeInterval(Double(index) / 1_000))
            nodes[node.id] = node
            return node.id
        }
        selectedChildIDs[parent] = ids.first
        touch(now)
        return ids
    }

    /// Appends one streamed token to a model passage.
    package mutating func append(_ token: StudioWritingToken, to id: UUID) {
        guard var node = nodes[id] else { return }
        node.text += token.text
        node.tokens = (node.tokens ?? []) + [token]
        nodes[id] = node
    }

    package mutating func finish(_ id: UUID, reason: String, now: Date = Date()) {
        nodes[id]?.finishReason = reason
        touch(now)
    }

    /// Writes the writer's text after `id`. A childless passage of the writer's own grows in place;
    /// otherwise the text becomes a new passage, so continuations already written stay reachable.
    @discardableResult
    package mutating func appendWriting(_ text: String, after id: UUID, now: Date = Date()) -> UUID {
        if let node = nodes[id], node.origin == .user, children(of: id).isEmpty {
            nodes[id]?.text += text
            touch(now)
            return id
        }
        let node = StudioWritingNode(parentID: id, text: text, origin: .user, createdAt: now)
        nodes[node.id] = node
        selectedChildIDs[id] = node.id
        touch(now)
        return node.id
    }

    /// Replaces a passage's text. The root and childless passages of the writer's own change in
    /// place; any other passage gets an edited sibling, so the original and what follows it remain.
    @discardableResult
    package mutating func edit(_ id: UUID, text: String, now: Date = Date()) -> UUID {
        guard let node = nodes[id] else { return id }
        if id == rootID || (node.origin == .user && children(of: id).isEmpty) {
            nodes[id]?.text = text
            nodes[id]?.tokens = nil
            touch(now)
            return id
        }
        let sibling = StudioWritingNode(parentID: node.parentID, text: text, origin: .user, createdAt: now)
        nodes[sibling.id] = sibling
        if let parent = node.parentID { selectedChildIDs[parent] = sibling.id }
        touch(now)
        return sibling.id
    }

    /// Splits a model passage before its token at `index` and returns the new passage holding the
    /// tokens before it. The original keeps its identity, the tokens from `index` on, and its children.
    @discardableResult
    package mutating func split(_ id: UUID, at index: Int, now: Date = Date()) -> UUID? {
        guard let node = nodes[id], let tokens = node.tokens, index > 0, index < tokens.count else { return nil }
        let head = Array(tokens[..<index]), tail = Array(tokens[index...])
        let prefix = StudioWritingNode(parentID: node.parentID, text: head.map(\.text).joined(), origin: .model,
                                       tokens: head, finishReason: nil, createdAt: node.createdAt)
        nodes[prefix.id] = prefix
        nodes[id]?.parentID = prefix.id
        nodes[id]?.text = tail.map(\.text).joined()
        nodes[id]?.tokens = tail
        if let parent = node.parentID, selectedChildIDs[parent] == id { selectedChildIDs[parent] = prefix.id }
        selectedChildIDs[prefix.id] = id
        touch(now)
        return prefix.id
    }

    /// Takes a different word at `index` in a model passage: the passage splits there and a new
    /// branch starts with `alternative`. Returns the new branch, which ends the current path.
    @discardableResult
    package mutating func fork(_ id: UUID, at index: Int, with alternative: StudioWritingAlternative,
                               now: Date = Date()) -> UUID? {
        guard let node = nodes[id], let tokens = node.tokens, tokens.indices.contains(index) else { return nil }
        let parent: UUID?
        if index == 0 {
            parent = node.parentID
        } else {
            parent = split(id, at: index, now: now)
        }
        guard let parent else { return nil }
        let branch = StudioWritingNode(parentID: parent, text: alternative.text, origin: .model,
                                       tokens: [StudioWritingToken(tokenID: alternative.tokenID, text: alternative.text,
                                                                   logprob: alternative.logprob)],
                                       finishReason: "fork", createdAt: now)
        nodes[branch.id] = branch
        selectedChildIDs[parent] = branch.id
        currentID = branch.id
        touch(now)
        return branch.id
    }

    /// Removes a passage and everything below it. The root stays; the path moves up if it ran through it.
    package mutating func deleteSubtree(_ id: UUID, now: Date = Date()) {
        guard id != rootID, let node = nodes[id] else { return }
        let removed = [id] + descendants(of: id)
        if removed.contains(currentID) { currentID = node.parentID ?? rootID }
        for item in removed { removeNode(item) }
        if let parent = node.parentID, selectedChildIDs[parent] == id {
            selectedChildIDs[parent] = children(of: parent).first?.id
        }
        touch(now)
    }

    package mutating func toggleBookmark(_ id: UUID, now: Date = Date()) {
        nodes[id]?.bookmarked.toggle()
        touch(now)
    }

    /// Moves the end of the path to `id` and remembers the branch choices that lead there.
    package mutating func move(to id: UUID) {
        guard nodes[id] != nil else { return }
        currentID = id
        for node in path(to: id) {
            if let parent = node.parentID { selectedChildIDs[parent] = node.id }
        }
    }

    package mutating func select(child id: UUID) {
        guard let parent = nodes[id]?.parentID else { return }
        selectedChildIDs[parent] = id
    }

    mutating func touch(_ now: Date) { modifiedAt = now }

    // MARK: Export

    /// The current path as plain text: the draft as it reads now.
    package var currentText: String { prompt(through: currentID) }

    /// A title from the opening words, for a document the writer has not named.
    package var suggestedTitle: String {
        let words = root.text.split(whereSeparator: \.isWhitespace).prefix(6).joined(separator: " ")
        return words.isEmpty ? "Untitled" : words
    }

    /// The current path as Markdown, under the document's title.
    package var markdown: String {
        "# \(title)\n\n" + currentText.trimmingCharacters(in: .whitespacesAndNewlines) + "\n"
    }
}
