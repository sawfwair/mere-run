import AppKit
import StudioKit
import SwiftUI
import UniformTypeIdentifiers

/// Write ▸ Draft: branching drafts continued by Inkling 2 Mini Base through the local server.
struct StudioWritePage: View {
    @EnvironmentObject private var controller: MereRunController
    @EnvironmentObject private var navigation: NavigationModel
    @StateObject private var store = StudioWritingStore()
    @State private var session: StudioWritingSession?
    @AppStorage("write.documentID") private var openDocumentID = ""
    @AppStorage("write.showsDocuments") private var showsDocuments = true

    var body: some View {
        HStack(spacing: 0) {
            if showsDocuments {
                documentList
                    .frame(width: 210)
                Divider()
            }
            if let session {
                StudioWriteEditor(session: session, readiness: readiness, onStartServer: startServer,
                                  onInstall: { navigation.destination = StudioTask.modelsInstalled.destination },
                                  showsDocuments: $showsDocuments)
                    .id(session.document.id)
            } else {
                emptyState
            }
        }
        .background(MereRunTheme.background)
        .task {
            store.reload()
            if session == nil, let id = UUID(uuidString: openDocumentID) ?? store.summaries.first?.id {
                open(id)
            }
        }
    }

    // MARK: Readiness

    private var modelID: String { session?.document.modelID ?? StudioWritingDocument.defaultModelID }

    private var readiness: StudioWritingReadiness {
        let models = controller.modelStore
        let installed = models.hasInventory ? models.rows.contains { $0.id == modelID && $0.isInstalled } : nil
        let monitor = controller.servingMonitor
        return StudioWritingReadiness.evaluate(
            modelID: modelID, installed: installed, serverStarting: controller.localServer.phase == .starting,
            serverReachable: controller.localServer.phase.isServing,
            servedModelIDs: monitor.runtime?.models?.map(\.id))
    }

    private func startServer() {
        if let message = controller.localServer.start() { session?.lastError = message }
    }

    // MARK: Documents

    private var documentList: some View {
        VStack(spacing: 0) {
            HStack {
                Text("Drafts").font(MereRunTheme.sectionFont)
                Spacer()
                Button(action: newDocument) { Image(systemName: "square.and.pencil") }
                    .buttonStyle(.borderless)
                    .help("New Draft")
            }
            .padding(MereRunTheme.Spacing.sm)
            List(selection: Binding(get: { session?.document.id }, set: { if let id = $0 { open(id) } })) {
                ForEach(store.summaries) { summary in
                    VStack(alignment: .leading, spacing: 2) {
                        Text(summary.title).lineLimit(1)
                        Text("\(summary.passageCount) passages \u{00B7} \(summary.modifiedAt.formatted(.relative(presentation: .named)))")
                            .font(MereRunTheme.captionFont).foregroundStyle(MereRunTheme.textMuted)
                    }
                    .tag(summary.id)
                    .contextMenu {
                        Button("Show in Finder") { NSWorkspace.shared.activateFileViewerSelecting([summary.url]) }
                        Button("Move to Trash", role: .destructive) { trash(summary.id) }
                    }
                }
            }
            .listStyle(.sidebar)
            if let error = store.lastError {
                Text(error).font(MereRunTheme.captionFont).foregroundStyle(MereRunTheme.red).padding(MereRunTheme.Spacing.xs)
            }
        }
    }

    private var emptyState: some View {
        VStack(spacing: MereRunTheme.Spacing.md) {
            Image(systemName: StudioDomain.write.systemImage).font(.system(size: 36)).foregroundStyle(MereRunTheme.textMuted)
            Text(StudioTask.writeDraft.presentation.emptyTitle).font(MereRunTheme.displaySmallFont)
            Text(StudioTask.writeDraft.presentation.emptyMessage)
                .foregroundStyle(MereRunTheme.textSecondary).multilineTextAlignment(.center).frame(maxWidth: 420)
            Button("New Draft", action: newDocument).buttonStyle(.borderedProminent)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    private func makeSession(_ document: StudioWritingDocument) -> StudioWritingSession {
        let controller = controller
        return StudioWritingSession(document: document, store: store, client: StudioCompletionClient()) {
            StudioWritingEndpoint(completionsURL: controller.runtimeURL(path: "/v1/completions"),
                                  authorization: controller.runtimeAuthorizationHeader)
        }
    }

    private func newDocument() {
        session?.stop()
        let created = makeSession(StudioWritingDocument())
        created.save()
        session = created
        openDocumentID = created.document.id.uuidString
    }

    private func open(_ id: UUID) {
        guard session?.document.id != id else { return }
        do {
            session?.stop()
            session = makeSession(try store.load(id))
            openDocumentID = id.uuidString
        } catch {
            store.lastError = "Could not open the draft: \(error.localizedDescription)"
        }
    }

    private func trash(_ id: UUID) {
        if session?.document.id == id {
            session?.stop()
            session = nil
            openDocumentID = ""
        }
        do { try store.delete(id) } catch { store.lastError = "Could not move the draft to the Trash: \(error.localizedDescription)" }
    }
}

/// One open draft: the text, its branches, the map, and the inspector.
struct StudioWriteEditor: View {
    @ObservedObject var session: StudioWritingSession
    let readiness: StudioWritingReadiness
    let onStartServer: () -> Void
    let onInstall: () -> Void
    @Binding var showsDocuments: Bool

    @Environment(\.undoManager) private var undoManager
    @AppStorage("write.highlight") private var highlight = StudioWritingHighlight.odds
    @AppStorage("write.showsMap") private var showsMap = true
    @AppStorage("write.showsInspector") private var showsInspector = true
    @State private var composer = ""
    @State private var editing: StudioWritingNode?
    @State private var focusedToken: (node: UUID, index: Int)?
    @State private var peeking = false
    /// The token `NSEvent.addLocalMonitorForEvents` returns, kept to remove the monitor.
    @State private var keyMonitor: AnyObject?
    @FocusState private var composerFocused: Bool

    var body: some View {
        VStack(spacing: 0) {
            header
            if let message = readiness.message { readinessBanner(message) }
            if let error = session.lastError { errorBanner(error) }
            columns
            Divider()
            StudioWriteBranchTray(session: session)
        }
        .sheet(item: $editing, content: passageEditor)
        .focusedSceneValue(\.studioPageRun, pageRun)
        .onAppear {
            session.undoManager = undoManager
            installKeyMonitor()
        }
        .onChange(of: undoManager) { _, manager in session.undoManager = manager }
        .onDisappear {
            if let keyMonitor { NSEvent.removeMonitor(keyMonitor) }
            keyMonitor = nil
        }
    }

    // MARK: Layout

    private var columns: some View {
        HStack(spacing: 0) {
            if showsMap {
                StudioWriteMap(session: session).frame(width: 220)
                Divider()
            }
            VStack(spacing: 0) {
                StudioWriteDraftText(segments: segments, highlight: effectiveHighlight, popover: popover, onSelect: select)
                    .background(MereRunTheme.surface)
                composerBar
            }
            if showsInspector {
                Divider()
                StudioWriteInspector(session: session, focusedToken: token(focusedToken))
            }
        }
    }

    private var pageRun: StudioPageRun {
        let session = session
        let stop: (() -> Void)? = session.isGenerating ? { session.stop() } : nil
        return StudioPageRun(isEnabled: !session.isGenerating && readiness == .ready, run: generate, stop: stop)
    }

    private func passageEditor(_ node: StudioWritingNode) -> some View {
        let document = session.document
        let createsSibling = node.id != document.rootID && (node.origin == .model || !document.children(of: node.id).isEmpty)
        return StudioWritePassageEditor(
            original: node.text, createsSibling: createsSibling,
            onSave: { text in
                session.edit(node.id, text: text)
                editing = nil
            },
            onCancel: { editing = nil })
    }

    private var header: some View {
        HStack(spacing: MereRunTheme.Spacing.sm) {
            Button { showsDocuments.toggle() } label: { Image(systemName: "sidebar.left") }
                .buttonStyle(.borderless).help("Show Drafts")
            TextField("Title", text: Binding(get: { session.document.title }, set: { session.rename($0) }))
                .textFieldStyle(.plain)
                .font(MereRunTheme.sectionFont)
                .frame(maxWidth: 320)
            Spacer()
            Picker("Highlight", selection: $highlight) {
                ForEach(StudioWritingHighlight.allCases) { Text($0.title).tag($0) }
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .frame(width: 200)
            .help("Tint generated words by how likely they were, or where the loop changed them. Hold \u{2325} to peek.")
            Button { session.toggleBookmark() } label: {
                Image(systemName: session.current.bookmarked ? "bookmark.fill" : "bookmark")
            }
            .buttonStyle(.borderless).help("Bookmark this passage")
            Toggle(isOn: $showsMap) { Image(systemName: "point.3.connected.trianglepath.dotted") }
                .toggleStyle(.button).help("Show Map ([)")
            Toggle(isOn: $showsInspector) { Image(systemName: "slider.horizontal.3") }
                .toggleStyle(.button).help("Show Inspector (])")
            Menu {
                Button("Copy Draft") {
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString(session.document.currentText, forType: .string)
                }
                Button("Export Markdown\u{2026}") { export(markdown: true) }
                Button("Export Tree as JSON\u{2026}") { export(markdown: false) }
            } label: { Image(systemName: "square.and.arrow.up") }
                .menuStyle(.borderlessButton).fixedSize().help("Export")
        }
        .padding(.horizontal, MereRunTheme.Spacing.md)
        .padding(.vertical, MereRunTheme.Spacing.xs)
    }

    private var composerBar: some View {
        HStack(alignment: .bottom, spacing: MereRunTheme.Spacing.sm) {
            TextField(session.document.root.text.isEmpty ? "Begin your draft\u{2026}" : "Keep writing, or generate\u{2026}",
                      text: $composer, axis: .vertical)
                .textFieldStyle(.plain)
                .font(.system(.body, design: .serif))
                .lineLimit(1...6)
                .focused($composerFocused)
                .onSubmit(commitComposer)
                .padding(MereRunTheme.Spacing.xs)
                .background(MereRunTheme.surfaceRaised, in: RoundedRectangle(cornerRadius: MereRunTheme.Radius.base))
            if session.isGenerating {
                Button("Stop") { session.stop() }
                    .keyboardShortcut(.cancelAction)
            } else {
                Button("Generate", action: generate)
                    .buttonStyle(.borderedProminent)
                    .disabled(readiness != .ready)
                    .help("Write \(session.document.sampling.branches) continuations (\u{2318}\u{21A9})")
            }
        }
        .padding(MereRunTheme.Spacing.sm)
        .background(MereRunTheme.surface)
    }

    private func readinessBanner(_ message: String) -> some View {
        HStack(spacing: MereRunTheme.Spacing.sm) {
            Image(systemName: "info.circle").foregroundStyle(MereRunTheme.accent)
            Text(message).foregroundStyle(MereRunTheme.textSecondary)
            Spacer()
            switch readiness {
            case .notInstalled: Button("Show in Models", action: onInstall)
            case .serverStopped: Button("Start Server", action: onStartServer)
            case .serverStarting: ProgressView().controlSize(.small)
            case .modelUnavailable, .ready: EmptyView()
            }
        }
        .padding(.horizontal, MereRunTheme.Spacing.md)
        .padding(.vertical, MereRunTheme.Spacing.xs)
        .background(MereRunTheme.accentSoft)
    }

    private func errorBanner(_ message: String) -> some View {
        HStack {
            Image(systemName: "exclamationmark.triangle").foregroundStyle(MereRunTheme.red)
            Text(message).foregroundStyle(MereRunTheme.textSecondary).textSelection(.enabled)
            Spacer()
            Button { session.lastError = nil } label: { Image(systemName: "xmark") }.buttonStyle(.borderless)
        }
        .padding(.horizontal, MereRunTheme.Spacing.md)
        .padding(.vertical, MereRunTheme.Spacing.xs)
        .background(MereRunTheme.surfaceRaised)
    }

    // MARK: Draft

    private var effectiveHighlight: StudioWritingHighlight {
        guard peeking else { return highlight }
        return highlight == .none ? .odds : highlight
    }

    private var segments: [StudioWritingSegment] {
        StudioWritingDraftLayout.segments(session.document, highlight: effectiveHighlight, preview: session.selectedBranch)
    }

    private func token(_ reference: (node: UUID, index: Int)?) -> StudioWritingToken? {
        guard let reference, let tokens = session.document[reference.node]?.tokens,
              tokens.indices.contains(reference.index) else { return nil }
        return tokens[reference.index]
    }

    private func select(_ target: StudioWriteDraftTarget) {
        switch target {
        case .token(let node, let index): focusedToken = (node, index)
        case .preview(let node): session.move(to: node)
        case .passage(let node): editing = session.document[node]
        }
    }

    private func popover(_ target: StudioWriteDraftTarget, dismiss: @escaping () -> Void) -> AnyView? {
        guard case .token(let nodeID, let index) = target, let node = session.document[nodeID],
              let token = token((nodeID, index)) else { return nil }
        return AnyView(StudioWriteTokenPopover(
            token: token, canFork: !session.isGenerating && readiness == .ready,
            onFork: { alternative in
                dismiss()
                focusedToken = nil
                session.fork(nodeID, at: index, with: alternative)
            },
            onEdit: {
                dismiss()
                editing = node
            }))
    }

    // MARK: Actions

    private func commitComposer() {
        let text = composer
        composer = ""
        session.write(text)
    }

    private func generate() {
        commitComposer()
        session.generate()
    }

    private func export(markdown: Bool) {
        let panel = NSSavePanel()
        panel.nameFieldStringValue = session.document.title + (markdown ? ".md" : ".json")
        panel.allowedContentTypes = markdown ? [.init(filenameExtension: "md") ?? .plainText] : [.json]
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do {
            let data = markdown ? Data(session.document.markdown.utf8) : try StudioWritingStore.encoder.encode(session.document)
            try data.write(to: url, options: .atomic)
        } catch {
            session.lastError = "Could not export: \(error.localizedDescription)"
        }
    }

    /// Arrow keys, digits, and brackets drive the tree whenever no text field is being typed in;
    /// holding Option peeks at highlighting.
    private func installKeyMonitor() {
        guard keyMonitor == nil else { return }
        keyMonitor = NSEvent.addLocalMonitorForEvents(matching: [.keyDown, .flagsChanged]) { event -> NSEvent? in
            if event.type == .flagsChanged {
                peeking = event.modifierFlags.contains(.option)
                return event
            }
            if let responder = event.window?.firstResponder as? NSTextView, responder.isEditable { return event }
            guard event.modifierFlags.intersection([.command, .control, .option]).isEmpty,
                  handle(event) else { return event }
            return nil
        } as AnyObject?
    }

    private func handle(_ event: NSEvent) -> Bool {
        switch event.specialKey {
        case .leftArrow, .rightArrow:
            let offset = event.specialKey == .leftArrow ? -1 : 1
            if event.modifierFlags.contains(.shift) { session.selectSibling(offset: offset) } else { session.selectBranch(offset: offset) }
        case .downArrow: session.enterBranch()
        case .upArrow: session.goToParent()
        default:
            guard let character = event.charactersIgnoringModifiers?.first else { return false }
            switch character {
            case "[": showsMap.toggle()
            case "]": showsInspector.toggle()
            case "1"..."9": session.enterBranch(Int(String(character))! - 1)
            default: return false
            }
        }
        return true
    }
}
