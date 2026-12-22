import Foundation
import MereRunCore

enum ModelInventoryMode: String, Codable, Equatable {
    case fast
    case verified
    case measured
}

enum ModelInventoryVerification: String, Codable, Equatable {
    case checked
    case notChecked = "not_checked"
}

struct ModelInventorySnapshot: Equatable, Encodable {
    let rows: [ModelInventoryRow]
    let mode: ModelInventoryMode
    let complete: Bool
    let durationMs: Int
    /// Locations the scan skipped because they denied access or did not answer in time.
    var locationIssues: [ModelLocationIssue] = []

    var installedModelIDs: Set<String> {
        Set(rows.lazy.filter(\.isInstalled).map(\.id))
    }
}

struct ModelInventoryRow: Equatable, Encodable {
    let id: String
    let category: String
    let status: String
    let size: String?
    let manifestPresent: Bool
    let runtimeAvailable: Bool?
    let verification: ModelInventoryVerification
    var contextWindow: Int? = nil

    var isInstalled: Bool {
        status == "installed"
    }
}

extension ModelLocationIssue {
    /// One diagnostic line naming the skipped location and what to check.
    var diagnostic: String {
        switch problem {
        case .unresponsive:
            return "skipped \(path): not responding (check for a macOS volume-access prompt, "
                + "or a sleeping or disconnected disk)"
        case .denied:
            return "skipped \(path): access denied "
                + "(System Settings > Privacy & Security > Files & Folders)"
        }
    }
}

enum ModelInventory {
    /// Compatibility entry point for callers that explicitly expect measured sizes.
    static func rows(fileManager: FileManager = .default) -> [ModelInventoryRow] {
        snapshot(mode: .measured, fileManager: fileManager).rows
    }

    static func snapshot(
        mode: ModelInventoryMode,
        fileManager: FileManager = .default,
        locations: ModelLocationSnapshot? = nil,
        access: ModelLocationAccess = .shared
    ) -> ModelInventorySnapshot {
        let startedAt = Date()
        let usesDefaultLocations = locations == nil
        let locations = locations ?? MereRunModelLocations.snapshot(fileManager: fileManager)
        let resolver = ModelResolver(fileManager: fileManager, locations: locations, access: access)
        let specs = ManagedModelCatalog.allKnownSpecs
        let knownSpecs = Dictionary(uniqueKeysWithValues: specs.map { ($0.id, $0) })
        let idsInOrder = specs.map(\.id)
        let locationIssues = resolver.locationIssues()
        let unresponsive = Set(locationIssues.filter { $0.problem == .unresponsive }.map(\.path))
        var complete = locationIssues.isEmpty

        let rows = idsInOrder.map { id in
            let spec = knownSpecs[id]
            if mode == .fast {
                let result = fastRow(
                    id: id,
                    spec: spec,
                    resolver: resolver,
                    unresponsive: unresponsive,
                    fileManager: fileManager
                )
                complete = complete && result.complete
                return result.row
            }
            return checkedRow(
                id: id,
                spec: spec,
                resolver: resolver,
                measureSize: mode == .measured,
                usesDefaultLocations: usesDefaultLocations,
                primaryRoot: locations.primaryRoot,
                unresponsive: unresponsive,
                fileManager: fileManager
            )
        }

        let durationMs = max(0, Int(Date().timeIntervalSince(startedAt) * 1_000))
        return ModelInventorySnapshot(
            rows: rows,
            mode: mode,
            complete: complete,
            durationMs: durationMs,
            locationIssues: locationIssues
        )
    }

    private static func fastRow(
        id: String,
        spec: ManagedModelSpec?,
        resolver: ModelResolver,
        unresponsive: Set<String>,
        fileManager: FileManager
    ) -> (row: ModelInventoryRow, complete: Bool) {
        let candidateIDs = [id] + (spec?.resolutionFallbackIDs ?? [])
        var foundInvalid = false
        var foundManifest = false
        var complete = true
        var registeredBindingExists = false

        for candidateID in candidateIDs {
            guard let modelID = ModelResolver.ModelID(rawValue: candidateID) else { continue }
            for candidate in resolver.locationCandidates(for: modelID) {
                if candidate.kind == .registeredBinding {
                    registeredBindingExists = true
                }
                guard !unresponsive.contains(candidate.locationRootURL.path) else {
                    complete = false
                    continue
                }

                switch shallowDirectoryState(candidate.rootURL, fileManager: fileManager) {
                case .missing, .empty:
                    continue
                case .unavailable:
                    complete = false
                    continue
                case .available:
                    break
                }

                let manifestURL = candidate.rootURL.appendingPathComponent(MereRunModelManifest.filename)
                let manifestPresent = fileManager.fileExists(atPath: manifestURL.path)
                foundManifest = foundManifest || manifestPresent

                if manifestPresent {
                    guard let manifest = try? MereRunModelManifest.loadIfPresent(
                        from: candidate.rootURL,
                        fileManager: fileManager
                    ), manifest.id == candidateID else {
                        foundInvalid = true
                        continue
                    }
                } else if candidate.kind == .registeredSearchRoot {
                    continue
                }

                if candidate.kind.isExternallyManaged,
                   spec?.usageRestriction != nil,
                   !candidate.usageTermsAcknowledged {
                    foundInvalid = true
                    continue
                }

                return (
                    row: ModelInventoryRow(
                        id: id,
                        category: spec?.category.rawValue ?? inferCategory(for: id),
                        status: "installed",
                        size: nil,
                        manifestPresent: manifestPresent,
                        runtimeAvailable: true,
                        verification: .notChecked,
                        contextWindow: ModelContextWindow.read(at: candidate.rootURL)
                    ),
                    complete: complete
                )
            }
        }

        let status: String
        if foundInvalid {
            status = "invalid"
        } else if registeredBindingExists {
            status = "offline"
        } else {
            status = "missing"
        }
        return (
            row: ModelInventoryRow(
                id: id,
                category: spec?.category.rawValue ?? inferCategory(for: id),
                status: status,
                size: nil,
                manifestPresent: foundManifest,
                runtimeAvailable: false,
                verification: .notChecked
            ),
            complete: complete
        )
    }

    private static func checkedRow(
        id: String,
        spec: ManagedModelSpec?,
        resolver: ModelResolver,
        measureSize: Bool,
        usesDefaultLocations: Bool,
        primaryRoot: URL,
        unresponsive: Set<String>,
        fileManager: FileManager
    ) -> ModelInventoryRow {
        let status: String
        let measuredRoot: URL?

        let modelID = ModelResolver.ModelID(rawValue: id)
        let resolvedViaResolver = modelID.flatMap { resolver.resolveIfPresent($0) }
        let registeredBindings = (modelID.map { resolver.locationCandidates(for: $0) } ?? [])
            .filter { $0.kind == .registeredBinding }
        let readableBindings = registeredBindings.filter { !unresponsive.contains($0.locationRootURL.path) }

        // Avoid even a legacy-directory lookup on an unresponsive volume.
        let primaryStoreResponsive = !unresponsive.contains(primaryRoot.path)
        let flatDir = primaryStoreResponsive
            ? MereRunModelPaths.modelDir(id, in: primaryRoot, fileManager: fileManager)
            : primaryRoot.appendingPathComponent(id, isDirectory: true)
        let flatInstalled = primaryStoreResponsive && isNonEmptyDirectory(flatDir, fileManager: fileManager)
        let hasManagedManifest = primaryStoreResponsive && fileManager.fileExists(
            atPath: flatDir.appendingPathComponent(MereRunModelManifest.filename).path
        )
        let gemmaAliasInstall = primaryStoreResponsive
            ? gemmaAliasInstallURL(for: id, in: primaryRoot, fileManager: fileManager)
            : nil

        if let spec, spec.usesPinnedGeometryArtifacts {
            if let resolution = resolvedViaResolver {
                status = "installed"
                measuredRoot = resolution.rootURL
            } else if primaryStoreResponsive,
                      spec.requiresManagedConversion,
                      ManagedModelResolver.isManagedInstallComplete(
                          spec: spec,
                          at: flatDir,
                          fileManager: fileManager
                      ) {
                status = "conversion-required"
                measuredRoot = flatDir
            } else if flatInstalled {
                status = "invalid"
                measuredRoot = flatDir
            } else {
                status = "missing"
                measuredRoot = nil
            }
        } else if let resolution = resolvedViaResolver {
            status = "installed"
            measuredRoot = resolution.rootURL
        } else if let gemmaAliasInstall {
            status = "installed"
            measuredRoot = gemmaAliasInstall
        } else if primaryStoreResponsive,
                  let spec,
                  ManagedModelResolver.isManagedInstallComplete(
                      spec: spec,
                      at: flatDir,
                      fileManager: fileManager
                  ) || (usesDefaultLocations && spec.managedRuntimeURL(fileManager: fileManager) != nil) {
            status = "installed"
            measuredRoot = flatDir
        } else if flatInstalled {
            // Preserve manifest-less legacy roots, but never let a managed
            // manifest paper over broken links or missing runtime assets.
            status = hasManagedManifest ? "invalid" : "installed"
            measuredRoot = flatDir
        } else if !registeredBindings.isEmpty {
            let availableBinding = readableBindings.first {
                isNonEmptyDirectory($0.rootURL, fileManager: fileManager)
            }
            status = availableBinding == nil ? "offline" : "invalid"
            measuredRoot = availableBinding?.rootURL
        } else {
            status = "missing"
            measuredRoot = nil
        }

        let size = measureSize ? formattedSize(of: measuredRoot) : nil
        let manifestRoot = resolvedViaResolver?.rootURL ?? measuredRoot
        let manifestPresent = manifestRoot.map {
            fileManager.fileExists(
                atPath: $0.appendingPathComponent(MereRunModelManifest.filename).path
            )
        } ?? false
        return ModelInventoryRow(
            id: id,
            category: spec?.category.rawValue ?? inferCategory(for: id),
            status: status,
            size: size,
            manifestPresent: manifestPresent,
            runtimeAvailable: status == "installed",
            verification: .checked,
            contextWindow: status == "installed" ? measuredRoot.flatMap(ModelContextWindow.read(at:)) : nil
        )
    }

    private static func formattedSize(of url: URL?) -> String? {
        guard let url else { return nil }
        let bytes = FileSystemHelper.directorySize(at: url)
        return ByteCountFormatter.string(fromByteCount: bytes, countStyle: .file)
    }

    private enum ShallowDirectoryState {
        case missing
        case empty
        case available
        case unavailable
    }

    private static func shallowDirectoryState(
        _ url: URL,
        fileManager: FileManager
    ) -> ShallowDirectoryState {
        var isDir: ObjCBool = false
        guard fileManager.fileExists(atPath: url.path, isDirectory: &isDir), isDir.boolValue else {
            return .missing
        }
        do {
            let contents = try fileManager.contentsOfDirectoryResolvingSymlinks(at: url)
            return contents.isEmpty ? .empty : .available
        } catch {
            return .unavailable
        }
    }

    private static func isNonEmptyDirectory(_ url: URL, fileManager: FileManager) -> Bool {
        shallowDirectoryState(url, fileManager: fileManager) == .available
    }

    private static func gemmaAliasInstallURL(
        for id: String,
        in root: URL,
        fileManager: FileManager
    ) -> URL? {
        guard id == Gemma4Resources.defaultModelId else {
            return nil
        }

        let maxURL = MereRunModelPaths.modelDir(Gemma4Resources.maxModelId, in: root, fileManager: fileManager)
        if isNonEmptyDirectory(maxURL, fileManager: fileManager) {
            return maxURL
        }

        let nanoURL = MereRunModelPaths.modelDir(Gemma4Resources.nanoModelId, in: root, fileManager: fileManager)
        if isNonEmptyDirectory(nanoURL, fileManager: fileManager) {
            return nanoURL
        }

        return nil
    }

    private static func inferCategory(for id: String) -> String {
        if id.hasPrefix("text-chat-") { return "text-chat" }
        if id.hasPrefix("text-code-") { return "text-code" }
        if id.hasPrefix("text-embed-") { return "text-embed" }
        if id.hasPrefix("image-") { return "image" }
        if id.hasPrefix("speech-tts-") { return "speech-tts" }
        if id.hasPrefix("speech-asr-") { return "speech-asr" }
        if id.hasPrefix("vision-ocr-") { return "vision-ocr" }
        if id.hasPrefix("vision-vectorize-") { return "vision-vectorize" }
        if id.hasPrefix("vision-segment-") { return "vision-segment" }
        if id.hasPrefix("vision-ground-") { return "vision-ground" }
        if id.hasPrefix("music-") { return "music" }
        if id.hasPrefix("sfx-") { return "sfx" }
        if id.hasPrefix("video-") { return "video" }
        return "other"
    }
}
