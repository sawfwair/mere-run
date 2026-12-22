import Foundation
@testable import MereRunCore
import XCTest

final class MagentaRuntimeTests: XCTestCase {
    func testOnlyMagentaModelsSelectAnOptionalRuntime() {
        XCTAssertEqual(MagentaRuntime.forModel("music-magenta-rt2-small"), .rt2)
        XCTAssertEqual(MagentaRuntime.forModel("music-magenta-rt2-base"), .rt2)
        XCTAssertEqual(MagentaRuntime.forModel("music-magenta-rt3-base"), .rt3)
        XCTAssertNil(MagentaRuntime.forModel("music-acestep"))
    }

    func testCorruptDownloadDoesNotPublishAnIncompleteRuntime() async throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appending(path: UUID().uuidString)
        let cache = root.appending(path: "cache")
        try fm.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: root) }

        do {
            try await MagentaRuntime.rt2.installIfNeeded(in: cache) { relativePath in
                XCTAssertTrue(relativePath.hasSuffix("/magentart"))
                let download = root.appending(path: "bad-download")
                try Data("wrong binary".utf8).write(to: download)
                return download
            }
            XCTFail("An unverified library was accepted.")
        } catch {
            XCTAssertTrue(error.localizedDescription.contains("SHA-256"))
        }

        XCTAssertTrue(try fm.contentsOfDirectory(atPath: cache.path).isEmpty)
    }
}
