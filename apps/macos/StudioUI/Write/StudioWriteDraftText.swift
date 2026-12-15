import AppKit
import StudioKit
import SwiftUI

/// A run of the draft the writer clicked.
enum StudioWriteDraftTarget: Equatable {
    case token(node: UUID, index: Int)
    case passage(UUID)
    case preview(UUID)

    var url: URL {
        switch self {
        case .token(let node, let index): return URL(string: "mererun-write://token/\(node.uuidString)/\(index)")!
        case .passage(let node): return URL(string: "mererun-write://passage/\(node.uuidString)")!
        case .preview(let node): return URL(string: "mererun-write://preview/\(node.uuidString)")!
        }
    }

    init?(url: URL) {
        guard url.scheme == "mererun-write", let kind = url.host() else { return nil }
        let parts = url.pathComponents.filter { $0 != "/" }
        guard let node = parts.first.flatMap(UUID.init(uuidString:)) else { return nil }
        switch kind {
        case "token":
            guard parts.count == 2, let index = Int(parts[1]) else { return nil }
            self = .token(node: node, index: index)
        case "passage": self = .passage(node)
        case "preview": self = .preview(node)
        default: return nil
        }
    }
}

/// The draft as one continuous text: the writer's passages, the model's tokens (each clickable),
/// and the selected branch as a muted preview. Clicking a run opens `popover` beside it.
struct StudioWriteDraftText: NSViewRepresentable {
    let segments: [StudioWritingSegment]
    let highlight: StudioWritingHighlight
    /// The popover for a clicked run, given a closure that dismisses it; nil shows none.
    let popover: (StudioWriteDraftTarget, @escaping () -> Void) -> AnyView?
    let onSelect: (StudioWriteDraftTarget) -> Void

    static let fontSize: CGFloat = 17

    func makeCoordinator() -> Coordinator { Coordinator() }

    func makeNSView(context: Context) -> NSScrollView {
        let scrollView = NSTextView.scrollableTextView()
        scrollView.drawsBackground = false
        scrollView.hasVerticalScroller = true
        guard let textView = scrollView.documentView as? NSTextView else { return scrollView }
        textView.isEditable = false
        textView.isSelectable = true
        textView.drawsBackground = false
        textView.textContainerInset = NSSize(width: 28, height: 24)
        textView.linkTextAttributes = [.cursor: NSCursor.pointingHand]
        textView.delegate = context.coordinator
        textView.setAccessibilityLabel("Draft")
        context.coordinator.textView = textView
        return scrollView
    }

    func updateNSView(_ scrollView: NSScrollView, context: Context) {
        let coordinator = context.coordinator
        coordinator.popover = popover
        coordinator.onSelect = onSelect
        guard coordinator.rendered != segments || coordinator.renderedHighlight != highlight,
              let textView = coordinator.textView, let storage = textView.textStorage else { return }
        let atBottom = scrollView.documentVisibleRect.maxY >= (scrollView.documentView?.bounds.height ?? 0) - 40
        storage.setAttributedString(Self.attributedText(segments, highlight: highlight))
        coordinator.rendered = segments
        coordinator.renderedHighlight = highlight
        if atBottom { textView.scrollToEndOfDocument(nil) }
    }

    static func attributedText(_ segments: [StudioWritingSegment], highlight: StudioWritingHighlight) -> NSAttributedString {
        let text = NSMutableAttributedString()
        let font = NSFont(descriptor: NSFont.systemFont(ofSize: fontSize).fontDescriptor.withDesign(.serif)
                          ?? NSFont.systemFont(ofSize: fontSize).fontDescriptor, size: fontSize)
            ?? NSFont.systemFont(ofSize: fontSize)
        let paragraph = NSMutableParagraphStyle()
        paragraph.lineSpacing = 5
        paragraph.paragraphSpacing = 8
        let tint = highlight == .loops ? NSColor(MereRunTheme.green) : NSColor(MereRunTheme.yellow)
        for segment in segments {
            var attributes: [NSAttributedString.Key: Any] = [.font: font, .paragraphStyle: paragraph]
            switch segment.kind {
            case .writing:
                attributes[.foregroundColor] = NSColor(MereRunTheme.textPrimary)
                attributes[.link] = StudioWriteDraftTarget.passage(segment.nodeID).url
            case .token(let index):
                attributes[.foregroundColor] = NSColor(MereRunTheme.textSecondary)
                attributes[.link] = StudioWriteDraftTarget.token(node: segment.nodeID, index: index).url
                if segment.emphasis > 0.05 {
                    attributes[.backgroundColor] = tint.withAlphaComponent(0.12 + 0.43 * segment.emphasis)
                }
            case .preview:
                attributes[.foregroundColor] = NSColor(MereRunTheme.textMuted).withAlphaComponent(0.7)
                attributes[.link] = StudioWriteDraftTarget.preview(segment.nodeID).url
            }
            text.append(NSAttributedString(string: segment.text, attributes: attributes))
        }
        return text
    }

    final class Coordinator: NSObject, NSTextViewDelegate {
        weak var textView: NSTextView?
        var rendered: [StudioWritingSegment] = []
        var renderedHighlight: StudioWritingHighlight = .none
        var popover: ((StudioWriteDraftTarget, @escaping () -> Void) -> AnyView?)?
        var onSelect: ((StudioWriteDraftTarget) -> Void)?
        private var shown: NSPopover?

        func textView(_ textView: NSTextView, clickedOnLink link: Any, at charIndex: Int) -> Bool {
            guard let url = link as? URL, let target = StudioWriteDraftTarget(url: url) else { return false }
            onSelect?(target)
            shown?.close()
            let dismiss = { [weak self] in
                self?.shown?.close()
                self?.shown = nil
            }
            guard let content = popover?(target, dismiss) else { return true }
            var effective = NSRange()
            _ = textView.textStorage?.attribute(.link, at: charIndex, effectiveRange: &effective)
            let screen = textView.firstRect(forCharacterRange: effective, actualRange: nil)
            guard let window = textView.window else { return true }
            let rect = textView.convert(window.convertFromScreen(screen), from: nil)
            let popover = NSPopover()
            popover.behavior = .transient
            popover.contentViewController = NSHostingController(rootView: content)
            popover.show(relativeTo: rect, of: textView, preferredEdge: .maxY)
            shown = popover
            return true
        }
    }
}
