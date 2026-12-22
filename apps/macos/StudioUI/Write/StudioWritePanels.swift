import StudioKit
import SwiftUI

/// The words the model almost chose at one position, and the choice to branch on one.
struct StudioWriteTokenPopover: View {
    let token: StudioWritingToken
    let canFork: Bool
    let onFork: (StudioWritingAlternative) -> Void
    let onEdit: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: MereRunTheme.Spacing.xs) {
            HStack {
                Text("Instead of \u{201C}\(Self.visible(token.text))\u{201D}")
                    .font(MereRunTheme.sectionFont)
                Spacer()
                if let probability = token.probability {
                    Text(Self.percent(probability)).font(MereRunTheme.monoFont).foregroundStyle(MereRunTheme.textSecondary)
                }
            }
            if token.alternatives.isEmpty {
                Text("This word has no recorded alternatives.").foregroundStyle(MereRunTheme.textSecondary)
            }
            ForEach(token.alternatives, id: \.tokenID) { alternative in
                Button {
                    onFork(alternative)
                } label: {
                    StudioWriteProbabilityRow(text: Self.visible(alternative.text), probability: alternative.probability,
                                              chosen: alternative.tokenID == token.tokenID)
                }
                .buttonStyle(.plain)
                .disabled(!canFork || alternative.tokenID == token.tokenID)
                .help(alternative.tokenID == token.tokenID ? "The word the model chose" : "Branch here with this word")
            }
            if let entropy = token.entropy {
                Text("Uncertainty \(entropy, format: .number.precision(.fractionLength(2))) nats")
                    .font(MereRunTheme.captionFont).foregroundStyle(MereRunTheme.textMuted)
            }
            Divider()
            Button("Edit Passage\u{2026}", action: onEdit)
        }
        .padding(MereRunTheme.Spacing.md)
        .frame(width: 280)
    }

    /// Spaces and line breaks made visible, so a runner-up of " " or "\n" can be told apart.
    static func visible(_ text: String) -> String {
        if text.isEmpty { return "\u{2205}" }
        return text.replacingOccurrences(of: "\n", with: "\u{21B5}").replacingOccurrences(of: " ", with: "\u{2423}")
    }

    static func percent(_ probability: Double) -> String {
        probability >= 0.995 ? "100%" : probability < 0.01 ? "<1%" : "\(Int((probability * 100).rounded()))%"
    }
}

/// A word and its probability as a bar.
struct StudioWriteProbabilityRow: View {
    let text: String
    let probability: Double
    let chosen: Bool

    var body: some View {
        HStack(spacing: MereRunTheme.Spacing.xs) {
            Text(text)
                .font(MereRunTheme.monoFont)
                .fontWeight(chosen ? .semibold : .regular)
                .lineLimit(1)
                .frame(width: 110, alignment: .leading)
            GeometryReader { geometry in
                RoundedRectangle(cornerRadius: 3)
                    .fill(chosen ? MereRunTheme.accent : MereRunTheme.accent.opacity(0.45))
                    .frame(width: max(2, geometry.size.width * probability))
            }
            .frame(height: 8)
            Text(StudioWriteTokenPopover.percent(probability))
                .font(MereRunTheme.captionFont).foregroundStyle(MereRunTheme.textSecondary)
                .frame(width: 40, alignment: .trailing)
        }
        .contentShape(Rectangle())
    }
}

/// Edits one passage. Passages others continue keep their text; the edit becomes a sibling.
struct StudioWritePassageEditor: View {
    let original: String
    let createsSibling: Bool
    let onSave: (String) -> Void
    let onCancel: () -> Void
    @State private var text: String

    init(original: String, createsSibling: Bool, onSave: @escaping (String) -> Void, onCancel: @escaping () -> Void) {
        self.original = original
        self.createsSibling = createsSibling
        self.onSave = onSave
        self.onCancel = onCancel
        _text = State(initialValue: original)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: MereRunTheme.Spacing.sm) {
            Text("Edit Passage").font(MereRunTheme.sectionFont)
            TextEditor(text: $text)
                .font(.system(.body, design: .serif))
                .frame(minWidth: 420, minHeight: 160)
                .scrollContentBackground(.hidden)
                .padding(MereRunTheme.Spacing.xs)
                .background(MereRunTheme.surface, in: RoundedRectangle(cornerRadius: MereRunTheme.Radius.base))
            if createsSibling {
                Text("The original stays as it is, with what follows it; your edit becomes a new branch beside it.")
                    .font(MereRunTheme.captionFont).foregroundStyle(MereRunTheme.textSecondary)
            }
            HStack {
                Spacer()
                Button("Cancel", role: .cancel, action: onCancel).keyboardShortcut(.cancelAction)
                Button("Save") { onSave(text) }
                    .keyboardShortcut(.defaultAction)
                    .disabled(text == original)
            }
        }
        .padding(MereRunTheme.Spacing.lg)
    }
}

/// The continuations of the current passage, side by side.
struct StudioWriteBranchTray: View {
    @ObservedObject var session: StudioWritingSession

    var body: some View {
        let branches = session.branches
        let selected = session.selectedBranch?.id
        Group {
            if branches.isEmpty {
                Text(session.isGenerating ? "Starting\u{2026}" : "No branches yet. Press \u{2318}\u{21A9} to generate continuations.")
                    .foregroundStyle(MereRunTheme.textSecondary)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                ScrollViewReader { proxy in
                    ScrollView(.horizontal) {
                        HStack(alignment: .top, spacing: MereRunTheme.Spacing.sm) {
                            ForEach(Array(branches.enumerated()), id: \.element.id) { index, branch in
                                card(branch, index: index, selected: branch.id == selected)
                                    .id(branch.id)
                            }
                        }
                        .padding(MereRunTheme.Spacing.sm)
                    }
                    .onChange(of: selected) { _, id in
                        guard let id else { return }
                        withAnimation(MereRunTheme.Motion.quick) { proxy.scrollTo(id) }
                    }
                }
            }
        }
        .frame(height: 150)
        .background(MereRunTheme.background)
    }

    private func card(_ branch: StudioWritingNode, index: Int, selected: Bool) -> some View {
        let generating = session.generatingIDs.contains(branch.id)
        let childCount = session.document.children(of: branch.id).count
        return VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 6) {
                Text("\(index + 1)").font(MereRunTheme.captionFont).foregroundStyle(MereRunTheme.textMuted)
                if branch.bookmarked { Image(systemName: "bookmark.fill").foregroundStyle(MereRunTheme.accent) }
                if branch.origin == .user { Image(systemName: "pencil").foregroundStyle(MereRunTheme.textMuted) }
                Spacer()
                if generating {
                    ProgressView().controlSize(.mini)
                } else if let confidence = StudioWritingLabel.confidence(branch) {
                    Text("\(confidence)%").font(MereRunTheme.captionFont).foregroundStyle(MereRunTheme.textMuted)
                        .help("Average probability of this branch's words")
                }
                if childCount > 0 {
                    Label("\(childCount)", systemImage: "arrow.triangle.branch")
                        .font(MereRunTheme.captionFont).foregroundStyle(MereRunTheme.textMuted)
                        .help("\(childCount) continuations below this branch")
                }
            }
            Text(branch.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                 ? " " : branch.text.trimmingCharacters(in: .whitespacesAndNewlines))
                .font(.system(.callout, design: .serif))
                .foregroundStyle(MereRunTheme.textPrimary)
                .lineLimit(5)
                .frame(maxWidth: .infinity, alignment: .topLeading)
        }
        .padding(MereRunTheme.Spacing.sm)
        .frame(width: 260, height: 126, alignment: .topLeading)
        .background(selected ? MereRunTheme.accentSoft : MereRunTheme.surface,
                    in: RoundedRectangle(cornerRadius: MereRunTheme.Radius.lg))
        .overlay(RoundedRectangle(cornerRadius: MereRunTheme.Radius.lg)
            .stroke(selected ? MereRunTheme.accent : MereRunTheme.border, lineWidth: selected ? 2 : 1))
        .contentShape(Rectangle())
        .onTapGesture(count: 2) { session.move(to: branch.id) }
        .onTapGesture { session.select(branch: branch.id) }
        .contextMenu {
            Button("Continue from This Branch") { session.move(to: branch.id) }
            Button(branch.bookmarked ? "Remove Bookmark" : "Bookmark") { session.toggleBookmark(branch.id) }
            Divider()
            Button("Delete Branch", role: .destructive) { session.delete(branch.id) }
                .disabled(generating)
        }
        .accessibilityElement(children: .combine)
        .accessibilityLabel("Branch \(index + 1)")
        .accessibilityAddTraits(selected ? .isSelected : [])
    }
}

/// Every passage as an indented outline, the current path highlighted.
struct StudioWriteMap: View {
    @ObservedObject var session: StudioWritingSession

    private struct Row: Identifiable {
        let node: StudioWritingNode
        let depth: Int
        var id: UUID { node.id }
    }

    var body: some View {
        let document = session.document
        let onPath = Set(document.currentPath.map(\.id))
        ScrollView {
            LazyVStack(alignment: .leading, spacing: 2) {
                ForEach(rows(document)) { row in
                    let current = row.node.id == document.currentID
                    HStack(spacing: 4) {
                        if row.node.bookmarked {
                            Image(systemName: "bookmark.fill").font(.caption2).foregroundStyle(MereRunTheme.accent)
                        }
                        Text(StudioWritingLabel.excerpt(row.node.text, limit: 40).isEmpty
                             ? "(empty)" : StudioWritingLabel.excerpt(row.node.text, limit: 40))
                            .font(.system(.caption, design: .serif))
                            .fontWeight(current ? .semibold : .regular)
                            .foregroundStyle(onPath.contains(row.node.id) ? MereRunTheme.textPrimary : MereRunTheme.textMuted)
                            .lineLimit(1)
                    }
                    .padding(.leading, CGFloat(row.depth) * 10)
                    .padding(.vertical, 3)
                    .padding(.horizontal, 6)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(current ? MereRunTheme.accentSoft : onPath.contains(row.node.id) ? MereRunTheme.surfaceRaised : .clear,
                                in: RoundedRectangle(cornerRadius: MereRunTheme.Radius.sm))
                    .contentShape(Rectangle())
                    .onTapGesture { session.move(to: row.node.id) }
                    .help(StudioWritingLabel.excerpt(row.node.text, limit: 200))
                }
            }
            .padding(MereRunTheme.Spacing.xs)
        }
        .background(MereRunTheme.background)
    }

    private func rows(_ document: StudioWritingDocument) -> [Row] {
        var rows: [Row] = []
        func visit(_ node: StudioWritingNode, depth: Int) {
            rows.append(Row(node: node, depth: depth))
            for child in document.children(of: node.id) { visit(child, depth: depth + 1) }
        }
        visit(document.root, depth: 0)
        return rows
    }
}

/// Sampling for the next batch, and the loop inspector for the word last clicked.
struct StudioWriteInspector: View {
    @ObservedObject var session: StudioWritingSession
    let focusedToken: StudioWritingToken?

    var body: some View {
        let binding = Binding(get: { session.document.sampling }, set: { session.setSampling($0) })
        ScrollView {
            VStack(alignment: .leading, spacing: MereRunTheme.Spacing.lg) {
                section("Branches") {
                    Stepper("\(binding.wrappedValue.branches) at a time", value: binding.branches,
                            in: StudioWritingSampling.branchRange)
                    Stepper("About \(binding.wrappedValue.maxTokens) tokens", value: binding.maxTokens,
                            in: StudioWritingSampling.tokenRange, step: 8)
                    Picker("Stop", selection: binding.stopMode) {
                        ForEach(StudioWritingStopMode.allCases) { Text($0.title).tag($0) }
                    }
                    .pickerStyle(.segmented)
                    Text(binding.wrappedValue.stopMode.help)
                        .font(MereRunTheme.captionFont).foregroundStyle(MereRunTheme.textSecondary)
                    if binding.wrappedValue.stopMode == .fork {
                        slider("Fork above", value: binding.forkEntropy, range: 0.5...6, format: "%.1f nats")
                    }
                }
                section("Sampling") {
                    slider("Temperature", value: binding.temperature, range: 0...2, format: "%.2f")
                    slider("Top-p", value: binding.topP, range: 0.05...1, format: "%.2f")
                    slider("Min-p", value: binding.minP, range: 0...0.5, format: "%.2f")
                }
                section("Loop") {
                    Picker("Passes", selection: binding.loopPasses) {
                        Text("1").tag(Int?.some(1))
                        Text("2").tag(Int?.some(2))
                        Text("3 (trained)").tag(Int?.none)
                    }
                    .pickerStyle(.segmented)
                    .help("Passes through Inkling's looped core for new words. Fewer than three is experimental.")
                    Toggle("Record each pass", isOn: binding.recordsPasses)
                        .help("Keep what passes 1 and 2 would have chosen, for Loops highlighting and the comparison below.")
                }
                if let focusedToken {
                    section("Word") { StudioWriteLoopComparison(token: focusedToken) }
                }
            }
            .padding(MereRunTheme.Spacing.md)
        }
        .frame(width: 280)
        .background(MereRunTheme.background)
    }

    private func section<Content: View>(_ title: String, @ViewBuilder content: () -> Content) -> some View {
        VStack(alignment: .leading, spacing: MereRunTheme.Spacing.xs) {
            Text(title).font(MereRunTheme.sectionFont)
            content()
        }
    }

    private func slider(_ title: String, value: Binding<Double>, range: ClosedRange<Double>, format: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack {
                Text(title)
                Spacer()
                Text(String(format: format, value.wrappedValue)).font(MereRunTheme.monoFont).foregroundStyle(MereRunTheme.textSecondary)
            }
            Slider(value: value, in: range)
        }
    }
}

/// One word under each loop pass: what each pass ranked highest and how sure it was.
struct StudioWriteLoopComparison: View {
    let token: StudioWritingToken

    var body: some View {
        VStack(alignment: .leading, spacing: MereRunTheme.Spacing.sm) {
            Text("\u{201C}\(StudioWriteTokenPopover.visible(token.text))\u{201D}").font(MereRunTheme.monoFont)
            if let passes = token.passes, !passes.isEmpty {
                if token.loopChangedChoice {
                    Label("The loop changed this word", systemImage: "arrow.triangle.2.circlepath")
                        .font(MereRunTheme.captionFont).foregroundStyle(MereRunTheme.green)
                }
                ForEach(passes, id: \.pass) { pass in
                    passColumn(title: "Pass \(pass.pass)", entropy: pass.entropy, alternatives: pass.alternatives)
                }
                passColumn(title: "Pass \(passes.count + 1) (final)", entropy: token.entropy,
                           alternatives: token.alternatives)
            } else {
                Text("Turn on Record each pass, then generate, to compare the loop's passes for new words.")
                    .font(MereRunTheme.captionFont).foregroundStyle(MereRunTheme.textSecondary)
                ForEach(token.alternatives.prefix(5), id: \.tokenID) { alternative in
                    StudioWriteProbabilityRow(text: StudioWriteTokenPopover.visible(alternative.text),
                                              probability: alternative.probability, chosen: alternative.tokenID == token.tokenID)
                }
            }
        }
    }

    private func passColumn(title: String, entropy: Double?, alternatives: [StudioWritingAlternative]) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            HStack {
                Text(title).font(MereRunTheme.captionFont)
                Spacer()
                if let entropy {
                    Text("\(entropy, format: .number.precision(.fractionLength(2))) nats")
                        .font(MereRunTheme.captionFont).foregroundStyle(MereRunTheme.textMuted)
                }
            }
            ForEach(alternatives.prefix(5), id: \.tokenID) { alternative in
                StudioWriteProbabilityRow(text: StudioWriteTokenPopover.visible(alternative.text),
                                          probability: alternative.probability, chosen: alternative.tokenID == token.tokenID)
            }
        }
    }
}
