import Foundation
import MereRunModelKit

package enum MagentaRuntime: String, Sendable {
    case rt2 = "magentart"
    case rt3 = "magentart3"

    private struct Asset {
        let path: String
        let byteCount: Int
        let sha256: String
    }

    package static func forModel(_ id: String) -> Self? {
        switch id {
        case MagentaRT2Resources.smallModelId, MagentaRT2Resources.baseModelId: .rt2
        case MagentaRT3Resources.modelID: .rt3
        default: nil
        }
    }

    private var assets: [Asset] {
        switch self {
        case .rt2:
            [
                Asset(path: rawValue, byteCount: 25_575_640,
                      sha256: "c297dbde4aac989172aa713e7f91f957a02ee3ef35740ebac98f5f5bb7b382f3"),
                Asset(path: "Resources/mlx.metallib", byteCount: 107_392_404,
                      sha256: "8a3a3b6c8b433adc2201f59e417619a6351e55d848ff23559803bab59a543a99"),
            ]
        case .rt3:
            [
                Asset(path: rawValue, byteCount: 21_852_960,
                      sha256: "51ab5e47c1998274e31d482a13457fc710b2b0af07b87f51a4375877ba78b765"),
                Asset(path: "Resources/mlx.metallib", byteCount: 136_014_112,
                      sha256: "f8687ada60ab28d6512c2a0fb5ad0448d9533ff420f787130849461a6353aae2"),
            ]
        }
    }

    private var version: String {
        assets.map(\.sha256).joined(separator: "-")
    }

    private var defaultModelID: String {
        switch self {
        case .rt2: MagentaRT2Resources.smallModelId
        case .rt3: MagentaRT3Resources.modelID
        }
    }

    private var cache: URL {
        MereRunModelPaths.modelsDir.appending(path: ".runtimes/magenta")
    }

    private var assetOrigin: URL {
        // The release bucket serves immutable runtime assets through its existing public worker.
        URL(string: "https://mere.run/releases/runtimes/magenta")!
    }

    private func directory(in cache: URL) -> URL {
        cache.appending(path: version).appending(path: "\(rawValue).framework", directoryHint: .isDirectory)
    }

    package func verifiedLibrary(modelID: String? = nil) throws -> URL {
        let directory = directory(in: cache)
        guard isComplete(directory) else {
            throw Failure.missing(modelID ?? defaultModelID)
        }
        return directory.appending(path: rawValue)
    }

    package func pendingDownloadBytes(modelsRoot: URL) -> Int? {
        #if os(macOS) && arch(arm64)
        let cache = modelsRoot.appending(path: ".runtimes/magenta")
        if !isComplete(directory(in: cache)) {
            return assets.reduce(0) { $0 + $1.byteCount }
        }
        #endif
        return nil
    }

    package func installIfNeeded() async throws {
        #if os(macOS) && arch(arm64)
        try await installIfNeeded(in: cache) { relativePath in
            let remote = assetOrigin.appending(path: relativePath)
            let (temporary, response) = try await URLSession.shared.download(from: remote)
            guard let response = response as? HTTPURLResponse, response.statusCode == 200 else {
                try? FileManager.default.removeItem(at: temporary)
                throw Failure.download(remote)
            }
            return temporary
        }
        #endif
    }

    /// Takes ownership of the temporary file returned by the downloader.
    package func installIfNeeded(
        in cache: URL,
        download: (String) async throws -> URL
    ) async throws {
        let destination = directory(in: cache)
        guard !isComplete(destination) else { return }

        let fm = FileManager.default
        let staging = cache.appending(path: UUID().uuidString, directoryHint: .isDirectory)
        try fm.createDirectory(at: staging.appending(path: "Resources"), withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: staging) }

        for asset in assets {
            let temporary = try await download("\(rawValue)/\(asset.sha256)/\(asset.path)")
            defer { try? fm.removeItem(at: temporary) }
            guard verifies(asset, at: temporary) else { throw Failure.integrity(asset.path) }
            let target = staging.appending(path: asset.path)
            try fm.moveItem(at: temporary, to: target)
            try fm.setAttributes([.posixPermissions: asset.path == rawValue ? 0o755 : 0o644], ofItemAtPath: target.path)
        }
        try Task.checkCancellation()

        let lock = try ModelStorageFileLock.acquire(hubDirectory: cache)
        defer { lock.unlock() }
        guard !isComplete(destination) else { return }
        try fm.createDirectory(at: destination.deletingLastPathComponent(), withIntermediateDirectories: true)
        if fm.fileExists(atPath: destination.path) {
            // Keep the old directory in place until every replacement file verifies.
            _ = try fm.replaceItemAt(destination, withItemAt: staging, options: .usingNewMetadataOnly)
        } else {
            try fm.moveItem(at: staging, to: destination)
        }
    }

    private func isComplete(_ directory: URL) -> Bool {
        assets.allSatisfy { verifies($0, at: directory.appending(path: $0.path)) }
    }

    private func verifies(_ asset: Asset, at url: URL) -> Bool {
        guard let values = try? url.resourceValues(forKeys: [.fileSizeKey, .isRegularFileKey, .isSymbolicLinkKey]),
              values.isRegularFile == true, values.isSymbolicLink == false, values.fileSize == asset.byteCount else {
            return false
        }
        return (try? ModelArtifactPin.fileSHA256(url)) == asset.sha256
    }

    private enum Failure: LocalizedError {
        case missing(String)
        case download(URL)
        case integrity(String)

        var errorDescription: String? {
            switch self {
            case .missing(let id):
                "The Magenta runtime is missing or damaged. Run `mere.run model pull \(id)` to install it."
            case .download(let url):
                "Could not download the Magenta runtime from \(url.absoluteString)."
            case .integrity(let path):
                "The Magenta runtime file \(path) did not match its expected size and SHA-256."
            }
        }
    }
}
