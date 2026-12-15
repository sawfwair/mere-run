import Foundation

/// A document in the list, without its tree.
package struct StudioWritingSummary: Identifiable, Equatable, Sendable {
    package let id: UUID
    package let title: String
    package let modifiedAt: Date
    package let passageCount: Int
    package let url: URL
}

/// Writing documents as plain JSON files, one per document, in a folder beside the Library.
/// The Library records finished runs; a draft changes continuously, so it keeps its own files.
@MainActor
package final class StudioWritingStore: ObservableObject {
    @Published package private(set) var summaries: [StudioWritingSummary] = []
    /// Why the last read or write failed, for the page to show.
    @Published package var lastError: String?

    package let directory: URL
    private let fileManager: FileManager
    private let trashItem: (URL) throws -> Void

    package init(directory: URL = StudioWritingStore.defaultDirectory(), fileManager: FileManager = .default,
                 trashItem: ((URL) throws -> Void)? = nil) {
        self.directory = directory
        self.fileManager = fileManager
        self.trashItem = trashItem ?? { url in try fileManager.trashItem(at: url, resultingItemURL: nil) }
    }

    /// `Writing` beside the Library's `App Library` folder.
    nonisolated package static func defaultDirectory() -> URL {
        FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("MereRun", isDirectory: true)
            .appendingPathComponent("Writing", isDirectory: true)
    }

    nonisolated package static var encoder: JSONEncoder {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        // Seconds since 2001 round-trip exactly, so branches made within a second keep their order.
        encoder.dateEncodingStrategy = .deferredToDate
        return encoder
    }

    nonisolated package static var decoder: JSONDecoder {
        JSONDecoder()
    }

    package func url(for id: UUID) -> URL {
        directory.appendingPathComponent("\(id.uuidString).json", isDirectory: false)
    }

    /// Re-reads the folder. Files that do not decode are skipped and named in `lastError`.
    package func reload() {
        guard fileManager.fileExists(atPath: directory.path) else {
            summaries = []
            return
        }
        do {
            let files = try fileManager.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
                .filter { $0.pathExtension == "json" }
            var unreadable: [String] = []
            summaries = files.compactMap { url in
                do {
                    let document = try Self.decoder.decode(StudioWritingDocument.self, from: Data(contentsOf: url))
                    return StudioWritingSummary(id: document.id, title: document.title, modifiedAt: document.modifiedAt,
                                                passageCount: document.nodeCount, url: url)
                } catch {
                    unreadable.append(url.lastPathComponent)
                    return nil
                }
            }.sorted { $0.modifiedAt > $1.modifiedAt }
            lastError = unreadable.isEmpty ? nil : "Could not read \(unreadable.joined(separator: ", "))."
        } catch {
            lastError = "Could not list \(directory.path): \(error.localizedDescription)"
        }
    }

    package func load(_ id: UUID) throws -> StudioWritingDocument {
        try Self.decoder.decode(StudioWritingDocument.self, from: Data(contentsOf: url(for: id)))
    }

    /// Writes the document atomically and refreshes its row in the list.
    package func save(_ document: StudioWritingDocument) throws {
        try fileManager.createDirectory(at: directory, withIntermediateDirectories: true)
        let url = url(for: document.id)
        try Self.encoder.encode(document).write(to: url, options: .atomic)
        let summary = StudioWritingSummary(id: document.id, title: document.title, modifiedAt: document.modifiedAt,
                                           passageCount: document.nodeCount, url: url)
        summaries.removeAll { $0.id == document.id }
        summaries.insert(summary, at: summaries.firstIndex { $0.modifiedAt <= summary.modifiedAt } ?? summaries.endIndex)
    }

    /// Moves the document's file to the Trash, so it can be recovered from Finder.
    package func delete(_ id: UUID) throws {
        let url = url(for: id)
        if fileManager.fileExists(atPath: url.path) { try trashItem(url) }
        summaries.removeAll { $0.id == id }
    }
}
