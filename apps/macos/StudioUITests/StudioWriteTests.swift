import AppKit
@testable import StudioKit
@testable import StudioUI
import SwiftUI
import XCTest

@MainActor
final class StudioWriteTests: XCTestCase {
    /// A draft with the writer's opening, a generated branch on the path, a sibling, and a
    /// selected continuation shown as the preview.
    static func fixtureDocument() -> StudioWritingDocument {
        let start = Date(timeIntervalSince1970: 1_788_527_400)
        var document = StudioWritingDocument(title: "The Lighthouse", opening: "The lighthouse keeper climbed the stairs", now: start)
        let first = document.addContinuations(under: document.rootID, count: 2, now: start)
        let words: [(String, Double, Int?)] = [(" one", -0.2, nil), (" last", -1.4, 31), (" time", -0.1, nil), (",", -0.9, nil),
                                               (" counting", -2.6, nil), (" each", -0.3, 33), (" step.", -0.4, nil)]
        for (index, word) in words.enumerated() {
            var token = StudioWritingToken(
                tokenID: index + 1, text: word.0, logprob: word.1, entropy: 1.5,
                alternatives: [StudioWritingAlternative(tokenID: index + 1, text: word.0, logprob: word.1),
                               StudioWritingAlternative(tokenID: index + 50, text: " final", logprob: word.1 - 0.8)])
            token.passes = [StudioWritingPassView(
                pass: 1, logprob: word.1 - 0.5, entropy: 2.1,
                alternatives: [StudioWritingAlternative(tokenID: word.2 ?? index + 1, text: word.2 == nil ? word.0 : " first",
                                                        logprob: -0.6)])]
            document.append(token, to: first[0])
        }
        document.append(StudioWritingToken(tokenID: 90, text: " slowly, out of breath.", logprob: -0.7), to: first[1])
        document.finish(first[0], reason: "stop")
        document.move(to: first[0])
        let next = document.addContinuations(under: first[0], count: 3, now: start.addingTimeInterval(5))
        for (id, text) in zip(next, [" The lamp was dark.", "\n\nBelow, the sea kept its own count.", " He thought of the ships."]) {
            document.append(StudioWritingToken(tokenID: 100, text: text, logprob: -0.5), to: id)
        }
        document.sampling.recordsPasses = true
        return document
    }

    func testDraftTargetsRoundTripThroughLinks() {
        let id = UUID()
        for target in [StudioWriteDraftTarget.token(node: id, index: 7), .passage(id), .preview(id)] {
            XCTAssertEqual(StudioWriteDraftTarget(url: target.url), target)
        }
        XCTAssertNil(StudioWriteDraftTarget(url: URL(string: "https://mere.run")!))
        XCTAssertNil(StudioWriteDraftTarget(url: URL(string: "mererun-write://token/\(id.uuidString)")!))
    }

    func testDraftTextLinksEveryRunAndTintsUnlikelyWords() {
        let document = Self.fixtureDocument()
        let segments = StudioWritingDraftLayout.segments(document, highlight: .odds,
                                                         preview: document.selectedChild(of: document.currentID))
        let text = StudioWriteDraftText.attributedText(segments, highlight: .odds)
        XCTAssertEqual(text.string, document.currentText + " The lamp was dark.")
        var links = 0
        var tinted = 0
        text.enumerateAttributes(in: NSRange(location: 0, length: text.length)) { attributes, _, _ in
            if attributes[.link] != nil { links += 1 }
            if attributes[.backgroundColor] != nil { tinted += 1 }
        }
        XCTAssertEqual(links, segments.count)
        XCTAssertEqual(tinted, segments.filter { $0.emphasis > 0.05 }.count)
        XCTAssertGreaterThan(tinted, 0)
    }

    func testPopoverShowsVisibleWhitespace() {
        XCTAssertEqual(StudioWriteTokenPopover.visible(" a\n"), "\u{2423}a\u{21B5}")
        XCTAssertEqual(StudioWriteTokenPopover.visible(""), "\u{2205}")
        XCTAssertEqual(StudioWriteTokenPopover.percent(0.004), "<1%")
        XCTAssertEqual(StudioWriteTokenPopover.percent(0.426), "43%")
    }

    /// Renders the editor when `MERERUN_STUDIO_SNAPSHOT_DIR` names a directory.
    func testEditorSnapshots() throws {
        guard let path = ProcessInfo.processInfo.environment["MERERUN_STUDIO_SNAPSHOT_DIR"], !path.isEmpty else {
            throw XCTSkip("Set MERERUN_STUDIO_SNAPSHOT_DIR to write Write page snapshots.")
        }
        let directory = URL(fileURLWithPath: NSString(string: path).expandingTildeInPath, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let storage = FileManager.default.temporaryDirectory.appendingPathComponent("Writing-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: storage) }
        let store = StudioWritingStore(directory: storage)
        for appearance in StudioSnapshotAppearance.allCases {
            let session = StudioWritingSession(document: Self.fixtureDocument(), store: store, client: StudioCompletionClient()) {
                StudioWritingEndpoint(completionsURL: URL(string: "http://127.0.0.1:9/v1/completions")!, authorization: nil)
            }
            let view = StudioWriteEditor(session: session, readiness: .ready, onStartServer: {}, onInstall: {},
                                         showsDocuments: .constant(false))
                .frame(width: 1_280, height: 800)
            let rep = try StudioSnapshotRenderer.render(view, size: CGSize(width: 1_280, height: 800), appearance: appearance)
            XCTAssertGreaterThan(StudioSnapshotRenderer.nonBlankCoverage(of: rep), 0.05)
            let data = try XCTUnwrap(rep.representation(using: .png, properties: [:]))
            try data.write(to: directory.appendingPathComponent("write-\(appearance.rawValue).png"), options: .atomic)
        }
    }
}
