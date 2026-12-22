import XCTest
@testable import MereRunCore

final class HubSnapshotTests: XCTestCase {
    func testHubSnapshotPatternMatchingPreservesNestedPaths() {
        XCTAssertTrue(HubSnapshot.matchesPath(
            "tokenizer/added_tokens.json",
            patterns: ["tokenizer/*"]
        ))
        XCTAssertTrue(HubSnapshot.matchesPath(
            "tokenizer/added_tokens.json",
            patterns: ["tokenizer/added_tokens.json"]
        ))
        XCTAssertTrue(HubSnapshot.matchesPath(
            "Qwen3-Coder-Next-Q4_K_M/subdir/model.gguf",
            patterns: ["Qwen3-Coder-Next-Q4_K_M/*"]
        ))
        XCTAssertTrue(HubSnapshot.matchesPath(
            "model-q4.gguf",
            patterns: ["*.gguf"]
        ))

        XCTAssertFalse(HubSnapshot.matchesPath(
            "added_tokens.json",
            patterns: ["tokenizer/*"]
        ))
        XCTAssertFalse(HubSnapshot.matchesPath(
            "tokenizer_config.json",
            patterns: ["tokenizer/*"]
        ))
    }

    func testRedirectResolutionDoesNotDoubleEncodeNestedHubPath() throws {
        let source = try XCTUnwrap(URL(string: "https://huggingface.co/org/repo/resolve/main/tokenizer/added_tokens.json"))
        let location = "/api/resolve-cache/models/org/repo/commit/tokenizer%2Fadded_tokens.json?etag=%22abc%22"
        let redirected = try XCTUnwrap(HubSnapshot.redirectURL(from: location, relativeTo: source))

        XCTAssertTrue(redirected.absoluteString.contains("tokenizer%2Fadded_tokens.json"))
        XCTAssertFalse(redirected.absoluteString.contains("tokenizer%252Fadded_tokens.json"))
    }

    func testRevisionKeysAreStableAndRevisionSpecific() {
        XCTAssertEqual(HubSnapshot.revisionKey("main"), HubSnapshot.revisionKey("main"))
        XCTAssertNotEqual(HubSnapshot.revisionKey("main"), HubSnapshot.revisionKey("feature"))
        XCTAssertEqual(HubSnapshot.revisionKey("main").count, 64)
    }

    func testBackgroundTransferIdentityIncludesPinnedPayloadIdentity() {
        let base = HubSnapshot.backgroundTransferID(
            repoType: "models",
            repoID: "mere/image",
            revision: "commit-a",
            relativePath: "weights/model.safetensors",
            etag: "etag-a"
        )
        let same = HubSnapshot.backgroundTransferID(
            repoType: "models",
            repoID: "mere/image",
            revision: "commit-a",
            relativePath: "weights/model.safetensors",
            etag: "etag-a"
        )
        let changedRevision = HubSnapshot.backgroundTransferID(
            repoType: "models",
            repoID: "mere/image",
            revision: "commit-b",
            relativePath: "weights/model.safetensors",
            etag: "etag-a"
        )

        XCTAssertEqual(base, same)
        XCTAssertNotEqual(base, changedRevision)
        XCTAssertEqual(base.count, 64)
    }

    #if !canImport(FoundationNetworking)
    func testBackgroundNetworkPolicyConfiguresEachRequest() throws {
        let url = try XCTUnwrap(URL(string: "https://example.test/model.safetensors"))

        let wifiOnly = HubDownloadNetworkPolicy.wifiOnly.applying(to: URLRequest(url: url))
        XCTAssertFalse(wifiOnly.allowsCellularAccess)
        XCTAssertFalse(wifiOnly.allowsExpensiveNetworkAccess)
        XCTAssertFalse(wifiOnly.allowsConstrainedNetworkAccess)

        let unrestricted = HubDownloadNetworkPolicy.allNetworks.applying(to: URLRequest(url: url))
        XCTAssertTrue(unrestricted.allowsCellularAccess)
        XCTAssertTrue(unrestricted.allowsExpensiveNetworkAccess)
        XCTAssertTrue(unrestricted.allowsConstrainedNetworkAccess)
    }

    func testBackgroundTransferTaskDescriptionRoundTripsDurableDestination() throws {
        let descriptor = HubBackgroundTransferSession.Descriptor(
            id: "transfer-id",
            stagingURL: URL(fileURLWithPath: "/tmp/mere run/background/transfer.download")
        )
        let encoded = try HubBackgroundTransferSession.taskDescription(for: descriptor)

        XCTAssertEqual(
            HubBackgroundTransferSession.descriptor(from: encoded),
            descriptor
        )
        XCTAssertNil(HubBackgroundTransferSession.descriptor(from: "not-base64"))
    }
    #endif

    func testMaterializedPatternClosureSupportsExactAndGlobSelections() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("mere-run-hub-closure-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(
            at: root.appendingPathComponent("cache", isDirectory: true),
            withIntermediateDirectories: true
        )
        try Data("config".utf8).write(to: root.appendingPathComponent("config.json"))
        try Data("weights".utf8).write(
            to: root.appendingPathComponent("cache/adaln-9.safetensors")
        )

        XCTAssertTrue(HubSnapshot.containsAllMaterializedPatterns(
            at: root,
            patterns: ["config.json", "cache/*.safetensors"]
        ))
        XCTAssertFalse(HubSnapshot.containsAllMaterializedPatterns(
            at: root,
            patterns: ["config.json", "transformer.safetensors"]
        ))
        XCTAssertFalse(HubSnapshot.containsAllMaterializedPatterns(at: root, patterns: []))
    }

    func testNextPageLinkResolution() throws {
        let source = try XCTUnwrap(URL(string: "https://huggingface.co/api/models/org/repo/tree/main"))
        let header = "<https://huggingface.co/api/models/org/repo/tree/main?cursor=abc>; rel=\"next\", <https://example.test/end>; rel=\"last\""
        let next = HubSnapshot.nextPageURL(from: header, relativeTo: source)

        XCTAssertEqual(next?.absoluteString, "https://huggingface.co/api/models/org/repo/tree/main?cursor=abc")
        XCTAssertNil(HubSnapshot.nextPageURL(from: nil, relativeTo: source))
    }

    func testRevisionInfoDecodesHubSha() throws {
        let data = Data(#"{"sha":"5ecdb67327fd37bb2e042aab12ff7391903235d3","id":"org/repo"}"#.utf8)
        let info = try JSONDecoder().decode(HubSnapshotRevisionInfo.self, from: data)
        XCTAssertEqual(info.sha, "5ecdb67327fd37bb2e042aab12ff7391903235d3")
    }

    func testRevisionLookupPinsTheSnapshotWhenTheTreeOmitsTheCommit() async throws {
        HubLookupProtocol.start(revisionStatus: 200, revisionBody: #"{"sha":"5ecdb67327fd37bb2e042aab12ff7391903235d3"}"#)
        defer { HubLookupProtocol.stop() }
        let bytes = try await lookupSnapshot().estimatedDownloadBytes()
        XCTAssertEqual(bytes, 42)
        XCTAssertEqual(HubLookupProtocol.requestedPaths, [
            "/api/models/\(HubLookupProtocol.repository)/tree/main",
            "/api/models/\(HubLookupProtocol.repository)/revision/main",
        ])
    }

    func testFailedRevisionLookupIsReported() async throws {
        HubLookupProtocol.start(revisionStatus: 503, revisionBody: "Hub is over capacity")
        defer { HubLookupProtocol.stop() }
        do {
            _ = try await lookupSnapshot().estimatedDownloadBytes()
            XCTFail("A failed revision lookup must stop the download")
        } catch {
            XCTAssertTrue("\(error)".contains("HTTP 503: Hub is over capacity"), "\(error)")
        }
    }

    private func lookupSnapshot() throws -> HubSnapshot {
        let cache = FileManager.default.temporaryDirectory
            .appendingPathComponent("mere-run-hub-lookup-\(UUID().uuidString)", isDirectory: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: cache) }
        return try HubSnapshot(options: HubSnapshotOptions(
            repoId: HubLookupProtocol.repository, patterns: ["*.json"], cacheDirectory: cache, accessToken: ""
        ))
    }

    func testPayloadIdentityAcceptsHubLFSAndGitBlobETags() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("mere-run-hub-etag-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let payload = root.appendingPathComponent("payload.bin")
        try Data("abc".utf8).write(to: payload)

        XCTAssertTrue(try HubSnapshot.payloadMatchesETag(
            at: payload,
            etag: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            byteCount: 3
        ))
        XCTAssertTrue(try HubSnapshot.payloadMatchesETag(
            at: payload,
            etag: "f2ba8f84ab5c1bce84a7b441cb1959cfc7093b7f",
            byteCount: 3
        ))
    }

    func testPayloadIdentityRejectsMismatchedOrOpaqueETags() throws {
        let payload = FileManager.default.temporaryDirectory
            .appendingPathComponent("mere-run-hub-etag-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: payload) }
        try Data("abc".utf8).write(to: payload)

        XCTAssertFalse(try HubSnapshot.payloadMatchesETag(
            at: payload,
            etag: String(repeating: "0", count: 64),
            byteCount: 3
        ))
        XCTAssertFalse(try HubSnapshot.payloadMatchesETag(
            at: payload,
            etag: "opaque-etag",
            byteCount: 3
        ))
    }

    func testContentReferenceFallsBackToSymlinkWhenHardLinksAreUnavailable() throws {
        enum UnsupportedLink: Error { case unavailable }

        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("mere-run-hub-reference-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let source = root.appendingPathComponent("blob")
        let destination = root.appendingPathComponent("snapshot-payload")
        try Data("shared".utf8).write(to: source)
        try Data("stale".utf8).write(to: destination)

        try HubSnapshot.materializeContentReference(
            from: source,
            to: destination,
            hardLink: { _, _ in throw UnsupportedLink.unavailable }
        )

        XCTAssertEqual(
            URL(fileURLWithPath: try FileManager.default.destinationOfSymbolicLink(
                atPath: destination.path
            )).standardizedFileURL,
            source.standardizedFileURL
        )
        XCTAssertEqual(try Data(contentsOf: destination), Data("shared".utf8))
        XCTAssertEqual(HubSnapshot.fileSize(at: destination), 6)
    }
}

/// Answers the Hub's tree and revision lookups for one repository. Like the real Hub, the tree omits the commit.
private final class HubLookupProtocol: URLProtocol, @unchecked Sendable {
    static let repository = "mere-run-tests/revision-lookup"
    private static let lock = NSLock()
    nonisolated(unsafe) private static var revision = (status: 200, body: "")
    nonisolated(unsafe) private static var paths: [String] = []

    static var requestedPaths: [String] { lock.withLock { paths } }

    static func start(revisionStatus: Int, revisionBody: String) {
        lock.withLock { revision = (revisionStatus, revisionBody); paths = [] }
        URLProtocol.registerClass(self)
    }

    static func stop() { URLProtocol.unregisterClass(self) }

    override class func canInit(with request: URLRequest) -> Bool { request.url?.path.contains(repository) == true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
    override func stopLoading() {}

    override func startLoading() {
        guard let url = request.url else { return }
        let revision = Self.lock.withLock { Self.paths.append(url.path); return Self.revision }
        let isTree = url.path.contains("/tree/")
        let body = isTree
            ? #"[{"type":"file","path":"config.json","size":42,"oid":"602b71f15d40ed68c5f96330e3f3175a76a32126"}]"#
            : revision.body
        guard let response = HTTPURLResponse(
            url: url, statusCode: isTree ? 200 : revision.status, httpVersion: nil, headerFields: nil
        ) else { return }
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: Data(body.utf8))
        client?.urlProtocolDidFinishLoading(self)
    }
}
