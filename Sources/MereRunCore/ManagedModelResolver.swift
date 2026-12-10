import Foundation
import Hub

public enum ManagedModelResolver {
    /// Interrupted transfers keep their durable install intent. Invalid input, credentials,
    /// certificates, and payloads require an explicit correction rather than automatic retry.
    public static func canResumeDownload(after error: Error) -> Bool {
        if let error = error as? ResolverError, case .downloadInterrupted = error { return true }
        if error is CancellationError { return true }
        if let error = error as? URLError {
            switch error.code {
            case .cancelled, .timedOut, .cannotFindHost, .cannotConnectToHost, .networkConnectionLost,
                 .dnsLookupFailed, .notConnectedToInternet, .internationalRoamingOff, .dataNotAllowed:
                return true
            default: return false
            }
        }
        if let error = error as? Hub.HubClientError {
            switch error {
            case .networkError(let underlying): return canResumeDownload(after: underlying)
            case .httpStatusCode(let code): return code == 408 || code == 429 || (500..<600).contains(code)
            default: return false
            }
        }
        #if !canImport(FoundationNetworking)
        if let error = error as? HubBackgroundTransferError, case .httpStatus(let code) = error {
            return code == 408 || code == 429 || (500..<600).contains(code)
        }
        #endif
        return false
    }

    /// Every download failure leaves the resolver as a `ResolverError`; the case records whether
    /// the transfer may resume, so callers that map resolver errors keep handling both.
    static func downloadFailure(_ error: Error) -> ResolverError {
        let message = error.localizedDescription
        return canResumeDownload(after: error) ? .downloadInterrupted(message) : .downloadFailed(message)
    }
    public enum RuntimeSource: String, Hashable, Sendable {
        case explicitPath
        case managedStore
        case hubSnapshot
    }

    public struct RuntimeResolution: Hashable, Sendable {
        public let spec: ManagedModelSpec
        public let url: URL
        public let source: RuntimeSource

        public init(spec: ManagedModelSpec, url: URL, source: RuntimeSource) {
            self.spec = spec
            self.url = url
            self.source = source
        }
    }

    public struct InstallResult: Hashable, Sendable {
        public let spec: ManagedModelSpec
        public let installURL: URL
        public let manifest: MereRunModelManifest?
        public let wasAlreadyInstalled: Bool

        public init(
            spec: ManagedModelSpec,
            installURL: URL,
            manifest: MereRunModelManifest?,
            wasAlreadyInstalled: Bool
        ) {
            self.spec = spec
            self.installURL = installURL
            self.manifest = manifest
            self.wasAlreadyInstalled = wasAlreadyInstalled
        }
    }

    public enum InstallProgress: Sendable, Hashable {
        case downloadingBytes(completed: Int64, total: Int64?)
        case downloadingPercent(percent: Int, speedBytesPerSecond: Double?)
        case extracting
    }

    public enum ResolverError: LocalizedError, Sendable {
        case unknownModelID(String)
        case invalidModelPath(String)
        case modelNotInstalled(String)
        case autoDownloadDisabled(String)
        case usageTermsNotAcknowledged(String)
        case unsupportedInstallShape(String)
        case downloadFailed(String)
        /// A transient transfer failure: the network dropped, the server was briefly unavailable,
        /// or the download was cancelled. The same install may be retried unchanged.
        case downloadInterrupted(String)
        case invalidInstalledModel(String)

        public var errorDescription: String? {
            switch self {
            case .unknownModelID(let id):
                return "Unknown canonical model id: \(id)"
            case .invalidModelPath(let path):
                return "Model path not found: \(path)"
            case .modelNotInstalled(let id):
                return "Model \(id) is not installed."
            case .autoDownloadDisabled(let id):
                return "Model \(id) is not installed and does not support auto-download in this command."
            case .usageTermsNotAcknowledged(let id):
                return "Model \(id) has third-party usage terms that must be reviewed and accepted before download."
            case .unsupportedInstallShape(let id):
                return "Managed install shape is not supported for \(id)."
            case .downloadFailed(let message), .downloadInterrupted(let message):
                return message
            case .invalidInstalledModel(let message):
                return message
            }
        }
    }

    public static func resolveInstalledModel(
        id: String,
        fileManager: FileManager = .default
    ) -> URL? {
        guard let spec = ManagedModelCatalog.spec(for: id) else {
            return nil
        }
        return spec.managedRuntimeURL(fileManager: fileManager)
    }

    public static func resolveForRuntime(
        requestedModel: String?,
        defaultModelID: String,
        allowAutoDownload: Bool = true,
        fileManager: FileManager = .default,
        progress: (@Sendable (PretrainedModelLoader.ProgressEvent) -> Void)? = nil
    ) async throws -> RuntimeResolution {
        if let explicit = resolveExplicitPath(from: requestedModel, fileManager: fileManager) {
            return RuntimeResolution(
                spec: try requiredSpec(id: defaultModelID),
                url: explicit,
                source: .explicitPath
            )
        }

        let effectiveID = normalizedRequestedID(requestedModel) ?? defaultModelID
        guard let spec = ManagedModelCatalog.spec(for: effectiveID) else {
            if let requestedModel, !requestedModel.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                throw ResolverError.invalidModelPath(requestedModel)
            }
            throw ResolverError.unknownModelID(effectiveID)
        }

        if let installed = spec.managedRuntimeURL(fileManager: fileManager) {
            return RuntimeResolution(spec: spec, url: installed, source: .managedStore)
        }

        guard allowAutoDownload, spec.runtimeAutoDownloadAllowed else {
            throw ResolverError.autoDownloadDisabled(spec.id)
        }

        if !spec.mountedHubFallbacks.isEmpty {
            let result = try await installManagedModel(
                id: spec.id,
                fileManager: fileManager,
                progress: { installProgress in
                    switch installProgress {
                    case .downloadingBytes(let completed, let total):
                        guard let total, total > 0 else {
                            progress?(.downloading(percent: 0))
                            return
                        }
                        let percent = min(100, max(0, Int(Double(completed) / Double(total) * 100)))
                        progress?(.downloading(percent: percent))
                    case .downloadingPercent(let percent, _):
                        progress?(.downloading(percent: percent))
                    case .extracting:
                        progress?(.extracting)
                    }
                }
            )
            return RuntimeResolution(
                spec: spec,
                url: spec.normalizedRootURL(result.installURL, fileManager: fileManager),
                source: .managedStore
            )
        }

        switch spec.installShape {
        case .directoryRoot:
            guard let hubFallback = spec.hubFallback else {
                throw ResolverError.downloadFailed(
                    ManagedModelCatalog.missingHubSourceMessage(for: spec.id)
                )
            }

            let snapshotURL = try await downloadHubSnapshot(config: hubFallback, progress: progress)
            try installBundledGeometryLicenseIfNeeded(
                for: spec,
                rootURL: snapshotURL,
                fileManager: fileManager
            )
            let normalized = spec.normalizedRootURL(snapshotURL, fileManager: fileManager)
            let missing = spec.missingPaths(in: normalized, fileManager: fileManager)
            guard missing.isEmpty else {
                throw ResolverError.invalidInstalledModel(
                    "Missing required files after Hugging Face download: \(missing.map(\.lastPathComponent).joined(separator: ", "))"
                )
            }
            return RuntimeResolution(spec: spec, url: normalized, source: .hubSnapshot)

        case .singleFile(let relativePath):
            guard let hubFallback = spec.hubFallback else {
                throw ResolverError.downloadFailed(
                    ManagedModelCatalog.missingHubSourceMessage(for: spec.id)
                )
            }
            do {
                let fileURL = try await PretrainedModelLoader.fromPretrainedFile(
                    modelPath: nil,
                    modelId: spec.id,
                    defaultModelIds: [spec.id],
                    relativePath: relativePath,
                    hubFallback: hubFallback,
                    fileManager: fileManager,
                    validate: { file, manager in
                        spec.validateRuntimeURL(file, fileManager: manager)
                    },
                    progress: progress
                )
                return RuntimeResolution(
                    spec: spec,
                    url: fileURL,
                    source: .hubSnapshot
                )
            } catch let error as PretrainedModelLoader.LoadError {
                throw ResolverError.downloadFailed(error.localizedDescription)
            }

        case .structuredRoot:
            guard let hubFallback = spec.hubFallback else {
                throw ResolverError.downloadFailed(
                    ManagedModelCatalog.missingHubSourceMessage(for: spec.id)
                )
            }

            try await MagentaRuntime.forModel(spec.id)?.installIfNeeded()
            let snapshotURL = try await downloadHubSnapshot(config: hubFallback, progress: progress)
            try normalizeManagedLayoutIfNeeded(for: spec, in: snapshotURL, fileManager: fileManager)
            let normalized = spec.normalizedRootURL(snapshotURL, fileManager: fileManager)
            let missing = spec.missingPaths(in: normalized, fileManager: fileManager)
            guard missing.isEmpty else {
                throw ResolverError.invalidInstalledModel(
                    "Missing required files after Hugging Face download: \(missing.map(\.path).joined(separator: ", "))"
                )
            }
            return RuntimeResolution(spec: spec, url: normalized, source: .hubSnapshot)
        }
    }

    public static func installManagedModel(
        id: String,
        force: Bool = false,
        usageTermsAcknowledged: Bool = false,
        hubCacheURL: URL? = nil,
        useBackgroundSession: Bool = false,
        backgroundNetworkPolicy: HubDownloadNetworkPolicy = .wifiOnly,
        fileManager: FileManager = .default,
        progress: (@Sendable (InstallProgress) -> Void)? = nil
    ) async throws -> InstallResult {
        let spec = try requiredSpec(id: id)
        let modelDir = spec.managedInstallRootURL()

        if spec.validationKind == .nemotronTranscribe {
            let lock = try ModelStorageFileLock.acquire(
                hubDirectory: HubSnapshot.resolvedDownloadBase(requested: hubCacheURL, fileManager: fileManager),
                fileManager: fileManager
            )
            defer { lock.unlock() }
            try NemotronTranscribeResources.preserveLegacyBF16Install(
                modelsRoot: modelDir.deletingLastPathComponent(), fileManager: fileManager
            )
        }

        if !force, isManagedInstallComplete(spec: spec, at: modelDir, fileManager: fileManager) {
            try await MagentaRuntime.forModel(spec.id)?.installIfNeeded()
            let manifest = try? MereRunModelManifest.loadIfPresent(from: modelDir, fileManager: fileManager)
            return InstallResult(spec: spec, installURL: modelDir, manifest: manifest, wasAlreadyInstalled: true)
        }

        if spec.usageRestriction != nil, !usageTermsAcknowledged {
            throw ResolverError.usageTermsNotAcknowledged(spec.id)
        }

        guard let hubFallback = spec.hubFallback else {
            throw ResolverError.downloadFailed(
                ManagedModelCatalog.missingHubSourceMessage(for: spec.id)
            )
        }

        try await MagentaRuntime.forModel(spec.id)?.installIfNeeded()

        let reuseRoots = fileManager.fileExists(atPath: modelDir.path) ? [modelDir] : []
        let snapshotURL = try await downloadHubSnapshotWithByteProgress(
            config: hubFallback,
            reuseRoots: reuseRoots,
            hubCacheURL: hubCacheURL,
            useBackgroundSession: useBackgroundSession,
            backgroundNetworkPolicy: backgroundNetworkPolicy,
            progress: progress
        )
        let mountedSnapshots = try await downloadMountedHubSnapshots(
            for: spec,
            modelDir: modelDir,
            hubCacheURL: hubCacheURL,
            useBackgroundSession: useBackgroundSession,
            backgroundNetworkPolicy: backgroundNetworkPolicy,
            fileManager: fileManager,
            progress: progress
        )
        let storageLock = try ModelStorageFileLock.acquire(
            hubDirectory: HubSnapshot.resolvedDownloadBase(
                requested: hubCacheURL,
                fileManager: fileManager
            ),
            fileManager: fileManager
        )
        defer { storageLock.unlock() }
        try normalizeManagedLayoutIfNeeded(for: spec, in: snapshotURL, fileManager: fileManager)
        return try publishManagedInstall(
            for: spec, snapshotURL: snapshotURL, mountedSnapshots: mountedSnapshots, modelDir: modelDir,
            usageTermsAcknowledged: usageTermsAcknowledged, fileManager: fileManager
        )
    }

    static func publishManagedInstall(
        for spec: ManagedModelSpec,
        snapshotURL: URL,
        mountedSnapshots: [(MountedHubFallbackConfig, URL)],
        modelDir: URL,
        usageTermsAcknowledged: Bool,
        replaceExisting: Bool = true,
        fileManager: FileManager
    ) throws -> InstallResult {
        let parentURL = modelDir.deletingLastPathComponent()
        try fileManager.createDirectory(at: parentURL, withIntermediateDirectories: true)
        let transactionID = UUID().uuidString
        let stagingURL = parentURL.appending(
            path: ".\(spec.id).staging.\(transactionID)",
            directoryHint: .isDirectory
        )
        defer { try? fileManager.removeItem(at: stagingURL) }
        let manifest = try materializeManagedInstallRoot(
            for: spec,
            snapshotURL: snapshotURL,
            mountedSnapshots: mountedSnapshots,
            modelDir: stagingURL,
            usageTermsAcknowledged: usageTermsAcknowledged,
            fileManager: fileManager
        )
        let stagedRoot = spec.normalizedRootURL(stagingURL, fileManager: fileManager)
        let stagedDiagnostics = spec.validationMessages(in: stagedRoot, fileManager: fileManager)
        guard stagedDiagnostics.isEmpty,
              spec.isManagedRootComplete(stagedRoot, fileManager: fileManager) else {
            let details = stagedDiagnostics.isEmpty
                ? "required files or pinned source identity do not match"
                : stagedDiagnostics.joined(separator: "; ")
            throw ResolverError.invalidInstalledModel(
                "Staged model is invalid: \(details)"
            )
        }
        try commitStagedManagedInstall(
            stagingURL: stagingURL,
            modelDir: modelDir,
            replaceExisting: replaceExisting,
            fileManager: fileManager
        ) { installedURL in
            let normalized = spec.normalizedRootURL(installedURL, fileManager: fileManager)
            let diagnostics = spec.validationMessages(in: normalized, fileManager: fileManager)
            guard diagnostics.isEmpty,
                  spec.isManagedRootComplete(normalized, fileManager: fileManager) else {
                let details = diagnostics.isEmpty
                    ? "required files or pinned source identity do not match"
                    : diagnostics.joined(separator: "; ")
                throw ResolverError.invalidInstalledModel(
                    "Installed model is invalid: \(details)"
                )
            }
            try installManagedAliasesIfNeeded(
                for: spec,
                rootURL: installedURL,
                fileManager: fileManager
            )
        }
        return InstallResult(spec: spec, installURL: modelDir, manifest: manifest, wasAlreadyInstalled: false)
    }

    public static func isManagedInstallComplete(
        spec: ManagedModelSpec,
        at rootURL: URL,
        fileManager: FileManager = .default
    ) -> Bool {
        guard spec.isManagedRootComplete(rootURL, fileManager: fileManager) else {
            return false
        }
        guard let manifest = try? MereRunModelManifest.loadIfPresent(from: rootURL, fileManager: fileManager),
              manifest.id == spec.id else {
            return false
        }
        return true
    }

    static func commitStagedManagedInstall(
        stagingURL: URL,
        modelDir: URL,
        replaceExisting: Bool = true,
        fileManager: FileManager = .default,
        finalValidation: (URL) throws -> Void
    ) throws {
        defer { try? fileManager.removeItem(at: stagingURL) }
        if !replaceExisting {
            try fileManager.moveItem(at: stagingURL, to: modelDir)
            do {
                try finalValidation(modelDir)
            } catch {
                try? fileManager.removeItem(at: modelDir)
                throw error
            }
            return
        }
        let previousURL = modelDir.deletingLastPathComponent().appending(
            path: ".\(modelDir.lastPathComponent).previous.\(UUID().uuidString)",
            directoryHint: .isDirectory
        )
        let hadPreviousInstall = fileManager.fileExists(atPath: modelDir.path)
        if hadPreviousInstall {
            try fileManager.moveItem(at: modelDir, to: previousURL)
        }
        do {
            try fileManager.moveItem(at: stagingURL, to: modelDir)
            try finalValidation(modelDir)
            if hadPreviousInstall {
                try fileManager.removeItem(at: previousURL)
            }
        } catch {
            if fileManager.fileExists(atPath: modelDir.path) {
                try? fileManager.removeItem(at: modelDir)
            }
            if hadPreviousInstall, fileManager.fileExists(atPath: previousURL.path) {
                do {
                    try fileManager.moveItem(at: previousURL, to: modelDir)
                } catch let rollbackError {
                    throw ResolverError.invalidInstalledModel(
                        "Managed install failed and rollback also failed: \(error.localizedDescription); rollback: \(rollbackError.localizedDescription)"
                    )
                }
            }
            throw error
        }
    }

    public static func estimatedManagedDownloadBytes(
        spec: ManagedModelSpec,
        at modelDir: URL,
        hubCacheURL: URL? = nil,
        fileManager: FileManager = .default
    ) async throws -> Int64? {
        guard let hubFallback = spec.hubFallback else { return nil }
        let primaryReuseRoots = fileManager.fileExists(atPath: modelDir.path) ? [modelDir] : []
        let primaryOptions = HubSnapshotOptions(
            repoId: hubFallback.repoId,
            revision: hubFallback.revision,
            patterns: hubFallback.patterns,
            cacheDirectory: hubCacheURL,
            reuseRoots: primaryReuseRoots
        )
        var total = try await estimatedDownloadBytes(
            options: primaryOptions,
            fileManager: fileManager
        )

        for mounted in spec.mountedHubFallbacks {
            let mountedRoot = modelDir.appending(
                path: mounted.destinationPath,
                directoryHint: .isDirectory
            )
            let mountedReuseRoots = fileManager.fileExists(atPath: mountedRoot.path)
                ? [mountedRoot]
                : []
            let options = HubSnapshotOptions(
                repoId: mounted.hubFallback.repoId,
                revision: mounted.hubFallback.revision,
                patterns: mounted.hubFallback.patterns,
                cacheDirectory: hubCacheURL,
                reuseRoots: mountedReuseRoots
            )
            let bytes = try await estimatedDownloadBytes(
                options: options,
                fileManager: fileManager
            )
            total = total > Int64.max - bytes ? Int64.max : total + bytes
        }
        return total
    }

    private static func estimatedDownloadBytes(
        options: HubSnapshotOptions,
        fileManager: FileManager
    ) async throws -> Int64 {
        if let cachedSnapshot = try HubSnapshot.cachedMaterializedSnapshotURL(
            options: options,
            fileManager: fileManager
        ), HubSnapshot.containsAllMaterializedPatterns(
            at: cachedSnapshot,
            patterns: options.patterns,
            fileManager: fileManager
        ) {
            return 0
        }
        return try await HubSnapshot(options: options).estimatedDownloadBytes()
    }

    private static func normalizedRequestedID(_ requestedModel: String?) -> String? {
        guard let requestedModel else { return nil }
        let trimmed = requestedModel.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed.lowercased()
    }

    private static func resolveExplicitPath(
        from requestedModel: String?,
        fileManager: FileManager
    ) -> URL? {
        guard let requestedModel else { return nil }
        let trimmed = requestedModel.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }

        let candidate = URL(fileURLWithPath: trimmed).standardizedFileURL
        guard fileManager.fileExists(atPath: candidate.path) else {
            return nil
        }
        return candidate
    }

    private static func requiredSpec(id: String) throws -> ManagedModelSpec {
        guard let spec = ManagedModelCatalog.spec(for: id) else {
            throw ResolverError.unknownModelID(id)
        }
        return spec
    }

    private static func installBundledGeometryLicenseIfNeeded(
        for spec: ManagedModelSpec,
        rootURL: URL,
        fileManager: FileManager
    ) throws {
        guard let pin = GeometryModelPins.pin(for: spec.id), pin.licenseEvidence != nil else {
            return
        }
        try pin.installBundledLicenseEvidence(in: rootURL, fileManager: fileManager)
    }

    private static func downloadHubSnapshot(
        config: HubFallbackConfig,
        progress: (@Sendable (PretrainedModelLoader.ProgressEvent) -> Void)?
    ) async throws -> URL {
        do {
            let snapshot = try HubSnapshot(
                options: HubSnapshotOptions(
                    repoId: config.repoId,
                    revision: config.revision,
                    patterns: config.patterns
                )
            )
            return try await snapshot.prepare { snapshotProgress in
                let percent = min(100, max(0, Int(snapshotProgress.fractionCompleted * 100)))
                progress?(.downloading(percent: percent))
            }
        } catch {
            throw downloadFailure(error)
        }
    }

    private static func downloadHubSnapshotWithByteProgress(
        config: HubFallbackConfig,
        reuseRoots: [URL] = [],
        hubCacheURL: URL? = nil,
        useBackgroundSession: Bool = false,
        backgroundNetworkPolicy: HubDownloadNetworkPolicy = .wifiOnly,
        progress: (@Sendable (InstallProgress) -> Void)?
    ) async throws -> URL {
        do {
            let snapshot = try HubSnapshot(
                options: HubSnapshotOptions(
                    repoId: config.repoId,
                    revision: config.revision,
                    patterns: config.patterns,
                    cacheDirectory: hubCacheURL,
                    useBackgroundSession: useBackgroundSession,
                    backgroundNetworkPolicy: backgroundNetworkPolicy,
                    reuseRoots: reuseRoots
                )
            )
            return try await snapshot.prepare { snapshotProgress in
                guard !config.patterns.isEmpty else {
                    let percent = min(100, max(0, Int(snapshotProgress.fractionCompleted * 100)))
                    progress?(.downloadingPercent(
                        percent: percent,
                        speedBytesPerSecond: snapshotProgress.estimatedSpeedBytesPerSecond
                    ))
                    return
                }

                let total = snapshotProgress.totalUnitCount > 0 ? snapshotProgress.totalUnitCount : nil
                progress?(.downloadingBytes(
                    completed: max(0, snapshotProgress.completedUnitCount),
                    total: total
                ))
            }
        } catch {
            throw downloadFailure(error)
        }
    }

    private static func downloadMountedHubSnapshots(
        for spec: ManagedModelSpec,
        modelDir: URL,
        hubCacheURL: URL? = nil,
        useBackgroundSession: Bool = false,
        backgroundNetworkPolicy: HubDownloadNetworkPolicy = .wifiOnly,
        fileManager: FileManager,
        progress: (@Sendable (InstallProgress) -> Void)?
    ) async throws -> [(MountedHubFallbackConfig, URL)] {
        var snapshots: [(MountedHubFallbackConfig, URL)] = []
        snapshots.reserveCapacity(spec.mountedHubFallbacks.count)

        for mounted in spec.mountedHubFallbacks {
            let mountedRoot = modelDir.appending(
                path: mounted.destinationPath,
                directoryHint: .isDirectory
            )
            let reuseRoots = fileManager.fileExists(atPath: mountedRoot.path) ? [mountedRoot] : []
            let snapshotURL = try await downloadHubSnapshotWithByteProgress(
                config: mounted.hubFallback,
                reuseRoots: reuseRoots,
                hubCacheURL: hubCacheURL,
                useBackgroundSession: useBackgroundSession,
                backgroundNetworkPolicy: backgroundNetworkPolicy,
                progress: progress
            )
            snapshots.append((mounted, snapshotURL))
        }

        return snapshots
    }

    private static func normalizeManagedLayoutIfNeeded(
        for spec: ManagedModelSpec,
        in rootURL: URL,
        fileManager: FileManager
    ) throws {
        switch spec.normalizationKind {
        case .none, .qwen3ASRNested, .parakeetNested, .musicACEStep, .musicACEStepLM:
            return
        }
    }

    static func materializeManagedInstallRoot(
        for spec: ManagedModelSpec,
        snapshotURL: URL,
        mountedSnapshots: [(MountedHubFallbackConfig, URL)] = [],
        modelDir: URL,
        usageTermsAcknowledged: Bool = false,
        fileManager: FileManager
    ) throws -> MereRunModelManifest? {
        try fileManager.createDirectory(at: modelDir, withIntermediateDirectories: true)
        let mountedDirectories = materializedDirectories(for: mountedSnapshots.map { $0.0.destinationPath })
        let mountedDestinationPaths = Set(mountedSnapshots.map { normalizedRelativePath($0.0.destinationPath) })
        try materializeSnapshotEntries(
            from: snapshotURL,
            to: modelDir,
            fileManager: fileManager,
            includedPatterns: spec.hubFallback?.patterns ?? [],
            materializedDirectoryPaths: mountedDirectories,
            excludedRelativePaths: mountedDestinationPaths
        )

        for (mounted, mountedSnapshotURL) in mountedSnapshots {
            let destinationURL = modelDir.appendingPathComponent(mounted.destinationPath, isDirectory: true)
            let sourceURL = mountedSnapshotSourceURL(
                snapshotURL: mountedSnapshotURL,
                destinationPath: mounted.destinationPath,
                fileManager: fileManager
            )
            try fileManager.createDirectory(at: destinationURL, withIntermediateDirectories: true)
            try materializeSnapshotEntries(
                from: sourceURL,
                to: destinationURL,
                fileManager: fileManager,
                includedPatterns: mountedPatterns(
                    mounted.hubFallback.patterns,
                    destinationPath: mounted.destinationPath,
                    sourceURL: sourceURL,
                    snapshotURL: mountedSnapshotURL
                )
            )
        }

        try installBundledGeometryLicenseIfNeeded(
            for: spec,
            rootURL: spec.normalizedRootURL(modelDir, fileManager: fileManager),
            fileManager: fileManager
        )

        return try MereRunModelManifest.writeTemplateIfKnown(
            modelId: spec.id,
            to: modelDir,
            usageTermsAcknowledged: usageTermsAcknowledged
        )
    }

    private static func mountedSnapshotSourceURL(
        snapshotURL: URL,
        destinationPath: String,
        fileManager: FileManager
    ) -> URL {
        let exactSourceURL = snapshotURL.appendingPathComponent(destinationPath, isDirectory: true)
        var isDirectory: ObjCBool = false
        if fileManager.fileExists(atPath: exactSourceURL.path, isDirectory: &isDirectory), isDirectory.boolValue {
            return exactSourceURL
        }
        return snapshotURL
    }

    private static func materializeSnapshotEntries(
        from snapshotURL: URL,
        to destinationRoot: URL,
        fileManager: FileManager,
        relativePath: String = "",
        includedPatterns: [String] = [],
        materializedDirectoryPaths: Set<String> = [],
        excludedRelativePaths: Set<String> = []
    ) throws {
        let entries = try fileManager.contentsOfDirectoryResolvingSymlinks(
            at: snapshotURL,
            includingPropertiesForKeys: [.isDirectoryKey],
            options: []
        )
        for entry in entries where entry.lastPathComponent != MereRunModelManifest.filename {
            let entryRelativePath = relativePath.isEmpty
                ? entry.lastPathComponent
                : "\(relativePath)/\(entry.lastPathComponent)"
            if isExcludedRelativePath(entryRelativePath, excludedRelativePaths: excludedRelativePaths) {
                continue
            }

            let linkURL = destinationRoot.appendingPathComponent(entry.lastPathComponent)
            let isDirectory = (try? entry.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true
            if isInternalSnapshotPath(entryRelativePath)
                || !shouldIncludeSnapshotEntry(
                    entryRelativePath,
                    isDirectory: isDirectory,
                    includedPatterns: includedPatterns
                ) {
                continue
            }
            if isDirectory && shouldMaterializeDirectory(entryRelativePath, materializedDirectoryPaths: materializedDirectoryPaths) {
                try fileManager.createDirectory(at: linkURL, withIntermediateDirectories: true)
                try materializeSnapshotEntries(
                    from: entry,
                    to: linkURL,
                    fileManager: fileManager,
                    relativePath: entryRelativePath,
                    includedPatterns: includedPatterns,
                    materializedDirectoryPaths: materializedDirectoryPaths,
                    excludedRelativePaths: excludedRelativePaths
                )
                continue
            }

            if fileManager.fileExists(atPath: linkURL.path) {
                try fileManager.removeItem(at: linkURL)
            }
            try createRelocatableSymlink(at: linkURL, to: entry, fileManager: fileManager)
        }
    }

    /// Managed installs must survive the app container moving (iOS relocates
    /// it on every update), so links into the store are created relative.
    static func createRelocatableSymlink(
        at linkURL: URL,
        to target: URL,
        fileManager: FileManager
    ) throws {
        // Resolve real paths on both sides (macOS aliases /var into
        // /private/var) so the shared prefix is found and the link comes out
        // relative rather than falling back to absolute.
        let linkComponents = linkURL.deletingLastPathComponent()
            .resolvingSymlinksInPath().standardizedFileURL.pathComponents
        let targetComponents = target
            .resolvingSymlinksInPath().standardizedFileURL.pathComponents
        var shared = 0
        while shared < min(linkComponents.count, targetComponents.count),
              linkComponents[shared] == targetComponents[shared] {
            shared += 1
        }
        guard shared > 1 else {
            try fileManager.createSymbolicLink(at: linkURL, withDestinationURL: target)
            return
        }
        let ups = Array(repeating: "..", count: linkComponents.count - shared)
        let destination = (ups + targetComponents[shared...]).joined(separator: "/")
        try fileManager.createSymbolicLink(atPath: linkURL.path, withDestinationPath: destination)
    }

    /// Re-points symlinks under the model store that still carry an absolute
    /// path from a previous app container. The payloads live at the same
    /// suffix under the current Application Support base; dangling links are
    /// recreated relative so they never break again.
    @discardableResult
    public static func repairRelocatedInstalls(
        modelsRoot: URL = MereRunModelPaths.modelsDir,
        applicationSupportBase: URL = MereRunModelPaths.applicationSupportBase,
        fileManager: FileManager = .default
    ) -> Int {
        guard let enumerator = fileManager.enumerator(
            at: modelsRoot,
            includingPropertiesForKeys: [.isSymbolicLinkKey],
            options: []
        ) else { return 0 }
        let marker = "/Application Support/"
        let basePath = applicationSupportBase.standardizedFileURL.path
        guard let baseMarkerRange = basePath.range(of: marker, options: .backwards) else { return 0 }
        let currentRoot = String(basePath[..<baseMarkerRange.upperBound])
        var repaired = 0
        for case let url as URL in enumerator {
            guard let values = try? url.resourceValues(forKeys: [.isSymbolicLinkKey]),
                  values.isSymbolicLink == true,
                  let destination = try? fileManager.destinationOfSymbolicLink(atPath: url.path),
                  destination.hasPrefix("/"),
                  !fileManager.fileExists(atPath: url.resolvingSymlinksInPath().path),
                  let oldMarkerRange = destination.range(of: marker, options: .backwards) else {
                continue
            }
            let suffix = String(destination[oldMarkerRange.upperBound...])
            let candidate = currentRoot + suffix
            guard fileManager.fileExists(atPath: candidate) else { continue }
            try? fileManager.removeItem(at: url)
            try? createRelocatableSymlink(
                at: url,
                to: URL(fileURLWithPath: candidate),
                fileManager: fileManager
            )
            repaired += 1
        }
        return repaired
    }

    private static func mountedPatterns(
        _ patterns: [String],
        destinationPath: String,
        sourceURL: URL,
        snapshotURL: URL
    ) -> [String] {
        guard sourceURL.standardizedFileURL.path != snapshotURL.standardizedFileURL.path else {
            return patterns
        }
        let prefix = normalizedRelativePath(destinationPath) + "/"
        return patterns.compactMap { pattern in
            pattern.hasPrefix(prefix) ? String(pattern.dropFirst(prefix.count)) : nil
        }
    }

    private static func isInternalSnapshotPath(_ relativePath: String) -> Bool {
        let components = relativePath.split(separator: "/")
        return components.contains(".cache")
            || relativePath == HubSnapshotReceipt.filename
    }

    private static func shouldIncludeSnapshotEntry(
        _ relativePath: String,
        isDirectory: Bool,
        includedPatterns: [String]
    ) -> Bool {
        guard !includedPatterns.isEmpty else { return true }
        if HubSnapshot.matchesPath(relativePath, patterns: includedPatterns) {
            return true
        }
        guard isDirectory else { return false }
        let prefix = relativePath + "/"
        return includedPatterns.contains { $0.hasPrefix(prefix) }
    }

    private static func materializedDirectories(for mountedDestinationPaths: [String]) -> Set<String> {
        var directories = Set<String>()
        for destinationPath in mountedDestinationPaths {
            let components = normalizedRelativePath(destinationPath)
                .split(separator: "/")
                .map(String.init)
            guard !components.isEmpty else { continue }
            var current: [String] = []
            for component in components {
                current.append(component)
                directories.insert(current.joined(separator: "/"))
            }
        }
        return directories
    }

    private static func shouldMaterializeDirectory(
        _ relativePath: String,
        materializedDirectoryPaths: Set<String>
    ) -> Bool {
        materializedDirectoryPaths.contains(relativePath)
            || materializedDirectoryPaths.contains(where: { $0.hasPrefix("\(relativePath)/") })
    }

    private static func isExcludedRelativePath(
        _ relativePath: String,
        excludedRelativePaths: Set<String>
    ) -> Bool {
        excludedRelativePaths.contains(relativePath)
            || excludedRelativePaths.contains(where: { relativePath.hasPrefix("\($0)/") })
    }

    private static func normalizedRelativePath(_ path: String) -> String {
        path.split(separator: "/").joined(separator: "/")
    }

    private static func installManagedAliasesIfNeeded(
        for spec: ManagedModelSpec,
        rootURL: URL,
        fileManager: FileManager
    ) throws {
        switch spec.aliasKind {
        case .none:
            return
        case .codegenGGUF:
            let aliasURL = MereRunModelPaths.modelsDir.appendingPathComponent(
                CodeGenResources.managedRelativePath,
                isDirectory: false
            )
            let preferredHubFile = rootURL.appendingPathComponent(CodeGenResources.hubGGUFPath, isDirectory: false)
            let targetURL = fileManager.fileExists(atPath: preferredHubFile.path)
                ? preferredHubFile
                : ManagedModelSpec.findFirstGGUFFile(in: rootURL, fileManager: fileManager)

            guard let targetURL else {
                throw ResolverError.invalidInstalledModel("No GGUF file found under \(rootURL.path)")
            }
            if fileManager.fileExists(atPath: aliasURL.path) {
                try? fileManager.removeItem(at: aliasURL)
            }
            try fileManager.createDirectory(at: aliasURL.deletingLastPathComponent(), withIntermediateDirectories: true)
            try createRelocatableSymlink(at: aliasURL, to: targetURL, fileManager: fileManager)
        }
    }

}
