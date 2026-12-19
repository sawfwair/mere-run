import ArgumentParser
import Foundation
import MereRunCore

struct ModelPull: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "pull",
        abstract: "Download a managed model into the local model store."
    )

    @Argument(help: "Canonical model id (for example: image-zimage-turbo-4bit, text-chat-gemma4-31b-bf16, or vision-chat-lfm25-3b-8bit). Omit when using --all.")
    var target: String?

    @Flag(name: [.long], help: "Pull every model that has a Hugging Face source.")
    var all: Bool = false

    @Flag(name: [.long], help: "Re-download even if the model is already installed.")
    var force: Bool = false

    @Option(
        name: [.customLong("cache-dir")],
        help: "Store downloaded Hub payloads in this cache directory (for example, on an external volume)."
    )
    var cacheDir: String?

    @Flag(name: [.short, .long], help: "Suppress progress output.")
    var quiet: Bool = false

    @Flag(name: [.long], help: "Bypass the Apple Silicon and unified-memory support check.")
    var allowUnsupported: Bool = false

    @Flag(
        name: [
            .customLong("accept-model-license"),
            .customLong("accept-license-terms"),
        ],
        help: "Confirm that you reviewed and accept all listed third-party model/component terms before downloading a restricted model."
    )
    var acceptModelLicense: Bool = false

    @Flag(name: [.customLong("preflight")], help: "Inspect support, source, disk, and install state without downloading.")
    var preflight: Bool = false

    @Flag(name: [.customLong("json")], help: "With --preflight, emit a structured JSON report.")
    var json: Bool = false

    func validate() throws {
        if target == nil && !all {
            throw ValidationError("Provide a model id or use --all.")
        }
        if target != nil && all {
            throw ValidationError("Specify either a model id or --all, not both.")
        }
        if json && !preflight {
            throw ValidationError("--json is only supported with --preflight for model pull.")
        }
    }

    func run() async throws {
        if preflight {
            try await runPreflight()
            return
        }

        if all {
            for spec in ManagedModelCatalog.allKnownSpecs {
                let support = ManagedModelCapabilityCatalog.support(for: spec)
                if !allowUnsupported, !support.isSupported {
                    if !quiet {
                        stderr("[\(spec.id)] skipping (unsupported: \(support.reasons.joined(separator: " ")))")
                    }
                    continue
                }
                if !spec.hasAnyManagedDownloadSource() {
                    if !quiet {
                        stderr("[\(spec.id)] skipping (no Hugging Face source in this public build)")
                    }
                    continue
                }
                let requiresUsageTermsAcknowledgement = spec.usageRestriction != nil
                    && (force || !isInstalledInUnifiedCatalog(spec))
                if requiresUsageTermsAcknowledgement, !acceptModelLicense {
                    if !quiet {
                        stderr(
                            "[\(spec.id)] skipping (pass --accept-model-license to review and accept its "
                                + "third-party model/component terms)"
                        )
                    }
                    continue
                }
                try await pullWithCompanions(spec)
            }
            return
        }

        guard let target else { return }
        guard let spec = ManagedModelCatalog.spec(for: target) else {
            throw ValidationError("Unknown canonical model id: \(target)")
        }
        try validateHardwareSupport(for: spec)
        if !spec.hasAnyManagedDownloadSource() {
            throw CleanExit.message(
                ManagedModelCatalog.missingHubSourceMessage(for: spec.id)
            )
        }
        try await pullWithCompanions(spec)
    }

    private func validateHardwareSupport(for spec: ManagedModelSpec) throws {
        guard !allowUnsupported else { return }
        let support = ManagedModelCapabilityCatalog.support(for: spec)
        guard support.isSupported else {
            throw ValidationError(
                """
                Model \(spec.id) is not supported on this machine.
                \(support.reasons.map { "- \($0)" }.joined(separator: "\n"))

                Run `mere.run model capabilities --all` to see supported models, or pass --allow-unsupported if you are intentionally using external hardware or accepting the risk.
                """
            )
        }
    }

    private func pullWithCompanions(_ spec: ManagedModelSpec) async throws {
        try await pull(spec)
        for companionID in spec.companionModelIDs {
            guard let companion = ManagedModelCatalog.spec(for: companionID) else {
                throw ValidationError("Unknown companion model id for \(spec.id): \(companionID)")
            }
            if !quiet {
                stderr("[\(spec.id)] pulling companion \(companion.id)")
            }
            try await pull(companion)
        }
    }

    private func pull(_ spec: ManagedModelSpec) async throws {
        let modelDir = spec.managedInstallRootURL()
        if !force, acceptModelLicense, ManagedModelResolver.isManagedInstallComplete(spec: spec, at: modelDir) {
            try acknowledgeInstalledUsageTerms(for: spec, at: modelDir)
        }
        if !force, isInstalledInUnifiedCatalog(spec) {
            try await MagentaRuntime.forModel(spec.id)?.installIfNeeded()
            if !quiet {
                let resolution = spec.modelID.flatMap { ModelResolver().resolveIfPresent($0) }
                if let resolution, resolution.isExternallyManaged {
                    stderr("[\(spec.id)] already available at read-only external location \(resolution.rootURL.path), skipping")
                } else {
                    stderr("[\(spec.id)] already installed, skipping (use --force to install into the primary store)")
                }
            }
            return
        }
        if !force, ManagedModelResolver.isManagedInstallComplete(spec: spec, at: modelDir) {
            try await MagentaRuntime.forModel(spec.id)?.installIfNeeded()
            if !quiet {
                if !spec.isManagedRuntimeReady(modelDir),
                   let guidance = spec.managedConversionGuidance(at: modelDir) {
                    stderr("[\(spec.id)] source already downloaded, skipping (use --force to re-download)")
                    stderr("  \(guidance)")
                } else {
                    stderr("[\(spec.id)] already installed, skipping (use --force to re-download)")
                }
            }
            return
        }
        if let message = licenseAcceptanceMessage(for: spec) {
            throw ValidationError(message)
        }
        if let restriction = spec.usageRestriction, !quiet {
            Self.usageTermsNotice(modelID: spec.id, restriction: restriction).forEach(stderr)
        }
        let incrementalDownloadBytes: Int64?
        if force {
            incrementalDownloadBytes = nil
        } else {
            incrementalDownloadBytes = try? await ManagedModelResolver.estimatedManagedDownloadBytes(
                spec: spec,
                at: modelDir,
                hubCacheURL: requestedHubCacheURL
            )
        }
        try ModelPullDiskPreflight.check(
            spec: spec,
            modelDir: modelDir,
            force: force,
            estimatedDownloadBytesOverride: incrementalDownloadBytes,
            hubCacheURL: requestedHubCacheURL
        ) { warning in
            guard !quiet else { return }
            stderr("  warning: \(warning)")
        }

        let result: ManagedModelResolver.InstallResult
        let progressPrinter = ModelPullProgressPrinter(modelID: spec.id)
        do {
            result = try await ManagedModelResolver.installManagedModel(
                id: spec.id,
                force: force,
                usageTermsAcknowledged: acceptModelLicense,
                hubCacheURL: requestedHubCacheURL,
                progress: { progress in
                    guard !quiet else { return }
                    stderrRaw("\r\(progressPrinter.render(progress))          ")
                }
            )
        } catch let error as ManagedModelResolver.ResolverError {
            if !quiet {
                stderrRaw("\n")
            }
            if case .invalidInstalledModel(let message) = error {
                throw ModelPullInstallError(
                    modelID: spec.id,
                    modelDir: modelDir,
                    hubRepoID: spec.hubFallback?.repoId,
                    details: [message]
                )
            }
            throw error
        }
        if !quiet {
            stderrRaw("\n")
        }

        if result.manifest != nil {
            let report = MereRunModelValidator.validate(modelRoot: modelDir, expectedModelID: spec.id)
            if !quiet {
                for warning in report.warnings {
                    stderr("  warning: \(warning)")
                }
                for error in report.errors {
                    stderr("  error: \(error)")
                }
            }
            var errors = report.errors
            if !spec.isManagedRuntimeReady(modelDir) {
                if spec.requiresManagedConversion,
                   ManagedModelResolver.isManagedInstallComplete(spec: spec, at: modelDir),
                   let guidance = spec.managedConversionGuidance(at: modelDir) {
                    if !quiet { stderr("  \(guidance)") }
                } else {
                    errors.append("Model was pulled but is not runnable or discoverable by `mere.run model list`.")
                }
            }
            if !errors.isEmpty {
                throw ModelPullInstallError(
                    modelID: spec.id,
                    modelDir: modelDir,
                    hubRepoID: spec.hubFallback?.repoId,
                    details: errors
                )
            }
        }

        if let requestedHubCacheURL, !quiet {
            stderr(
                "  model payload is stored in \(requestedHubCacheURL.path); disconnecting that volume makes this model unavailable"
            )
        }

        print(modelDir.path)
    }

    private func isInstalledInUnifiedCatalog(_ spec: ManagedModelSpec) -> Bool {
        guard let modelID = spec.modelID else {
            return spec.managedRuntimeURL() != nil
        }
        guard let resolution = ModelResolver().resolveIfPresent(modelID) else {
            return false
        }
        if resolution.isExternallyManaged,
           spec.isManagedRuntimeReady(resolution.rootURL) {
            return true
        }
        return ManagedModelResolver.isManagedInstallComplete(
            spec: spec,
            at: spec.managedInstallRootURL()
        )
    }

    /// Records acceptance on an installed managed model, with the same terms notice a download shows.
    @discardableResult
    func acknowledgeInstalledUsageTerms(
        for spec: ManagedModelSpec,
        at modelDir: URL,
        emit: (String) -> Void = { CLIStderr.write($0 + "\n") }
    ) throws -> Bool {
        guard let restriction = spec.usageRestriction else { return false }
        var manifest = try MereRunModelManifest.loadRequired(from: modelDir)
        guard manifest.usageTermsAcknowledged != true else { return false }
        if !quiet {
            Self.usageTermsNotice(modelID: spec.id, restriction: restriction).forEach(emit)
        }
        manifest.usageTerms = restriction.terms
        manifest.usageTermsAcknowledged = true
        try manifest.write(to: modelDir)
        if !quiet {
            emit("[\(spec.id)] recorded acceptance of installed model terms without downloading")
        }
        return true
    }

    static func usageTermsNotice(modelID: String, restriction: ManagedModelUsageRestriction) -> [String] {
        ["[\(modelID)] third-party usage terms: \(restriction.summary)"]
            + restriction.terms.flatMap { term in
                [
                    "  \(term.component): \(term.license)",
                    "    source: \(term.sourceRepoId)@\(term.sourceRevision)",
                    "    terms: \(term.licenseURL)",
                ]
            }
            + [
                "  You are responsible for determining whether your use complies with these terms.",
                "  By continuing, you confirm that you reviewed and accept these terms and agree to comply with them.",
            ]
    }

    private func stderr(_ message: String) {
        CLIStderr.write(message + "\n")
    }

    private func stderrRaw(_ message: String) {
        CLIStderr.write(message)
    }

    func licenseAcceptanceMessage(for spec: ManagedModelSpec) -> String? {
        guard let restriction = spec.usageRestriction, !acceptModelLicense else {
            return nil
        }
        let confirmation = "Re-run with --accept-model-license to confirm that you reviewed and accept "
            + "these terms and agree to comply with them. Download begins only after this confirmation."
        return """
        Model \(spec.id) has third-party usage terms: \(restriction.summary)
        \(restriction.terms.map { "- \($0.component): \($0.license)\n  \($0.licenseURL)" }.joined(separator: "\n"))
        Mere does not decide whether your intended use is permitted. You are responsible for compliance.
        \(confirmation)
        """
    }

    func makePreflightEnvelope(
        fileManager: FileManager = .default,
        hubCacheURL: URL? = nil,
        modelStoreURL: URL? = nil,
        estimatedDownloadBytesOverrides: [String: Int64] = [:],
        modelLocations: ModelLocationSnapshot? = nil,
        diskAvailableBytes: ((URL) -> Int64?)? = nil,
        now: @escaping () -> Date = Date.init
    ) -> ModelPullPreflightEnvelope {
        let input = ModelPullPreflightInput(
            target: target,
            all: all,
            force: force,
            allowUnsupported: allowUnsupported,
            acceptUsageTerms: acceptModelLicense,
            cacheDirectory: requestedHubCacheURL?.path,
            pullArgv: pullActionArguments(),
            cwd: fileManager.currentDirectoryPath
        )
        return ModelPullPreflightAnalyzer(
            input: input,
            fileManager: fileManager,
            hubCacheURL: hubCacheURL ?? requestedHubCacheURL,
            modelStoreURL: modelStoreURL,
            estimatedDownloadBytesOverrides: estimatedDownloadBytesOverrides,
            modelLocations: modelLocations,
            diskAvailableBytes: diskAvailableBytes,
            now: now
        ).envelope()
    }

    private func runPreflight() async throws {
        var estimatedDownloadBytesOverrides: [String: Int64] = [:]
        if !force, !all, let target, let spec = ManagedModelCatalog.spec(for: target) {
            let modelDir = spec.managedInstallRootURL()
            if !ManagedModelResolver.isManagedInstallComplete(spec: spec, at: modelDir),
               let estimate = try? await ManagedModelResolver.estimatedManagedDownloadBytes(
                   spec: spec,
                   at: modelDir,
                   hubCacheURL: requestedHubCacheURL
               ) {
                estimatedDownloadBytesOverrides[spec.id] = estimate
            }
        }
        let envelope = makePreflightEnvelope(
            estimatedDownloadBytesOverrides: estimatedDownloadBytesOverrides
        )
        if json {
            print(try StructuredRunOutput.encode(envelope))
        } else {
            print(envelope.summary)
            for diagnostic in envelope.diagnostics {
                print("[\(diagnostic.severity.rawValue)] \(diagnostic.title): \(diagnostic.message)")
            }
        }
        if envelope.status == .blocked {
            throw ExitCode.failure
        }
    }

    private func pullActionArguments() -> [String] {
        var args = ["mere.run", "model", "pull"]
        if all {
            args.append("--all")
        } else if let target {
            args.append(ManagedModelCatalog.spec(forExactID: target)?.id ?? target)
        }
        if force {
            args.append("--force")
        }
        if quiet {
            args.append("--quiet")
        }
        if allowUnsupported {
            args.append("--allow-unsupported")
        }
        if acceptModelLicense {
            args.append("--accept-model-license")
        }
        if let cacheDir {
            args += ["--cache-dir", cacheDir]
        }
        return args
    }

    private var requestedHubCacheURL: URL? {
        cacheDir.map {
            URL(fileURLWithPath: $0).standardizedFileURL
        }
    }
}

struct ModelPullInstallError: LocalizedError, Sendable {
    let modelID: String
    let modelDir: URL
    let hubRepoID: String?
    let details: [String]

    var errorDescription: String? {
        var lines: [String] = []
        lines.append("Model \(modelID) was not installed cleanly.")
        lines.append(contentsOf: details.map { "- \($0)" })
        lines.append("")
        lines.append("Model store: \(modelDir.path)")
        lines.append("Retry with: \(CLICommandDisplay.modelPullCommand(for: modelID))")
        lines.append("Use --force only if you intentionally want to replace a complete install.")
        if let hubRepoID,
           let hubCache = try? HubSnapshot.resolvedDownloadBase() {
            lines.append(
                "If this repeats, remove the stale Hub cache for \(hubRepoID) under \(hubCache.path)/models/ and retry."
            )
        }
        return lines.joined(separator: "\n")
    }
}

struct ModelPullDiskPreflight {
    static let bytesPerGiB: Int64 = 1_073_741_824
    static let safetyMarginBytes: Int64 = 2 * bytesPerGiB
    static let lowHeadroomWarningBytes: Int64 = 10 * bytesPerGiB
    static let minimumModelStoreBytes: Int64 = 64 * 1_048_576

    static func requiredBytes(estimatedDownloadBytes: Int64?) -> Int64? {
        guard let estimatedDownloadBytes else { return nil }
        return estimatedDownloadBytes + max(safetyMarginBytes, estimatedDownloadBytes / 5)
    }

    static func estimatedDownloadBytes(
        for spec: ManagedModelSpec,
        modelDir: URL,
        force: Bool,
        hubCacheURL: URL,
        fileManager: FileManager = .default
    ) -> Int64? {
        if !force,
           spec.mountedHubFallbacks.isEmpty,
           let config = spec.hubFallback,
           let cachedSnapshot = try? HubSnapshot.cachedMaterializedSnapshotURL(
            options: HubSnapshotOptions(
                repoId: config.repoId,
                revision: config.revision,
                patterns: config.patterns,
                cacheDirectory: hubCacheURL,
                offline: true
           ),
           fileManager: fileManager
           ),
           HubSnapshot.containsAllMaterializedPatterns(
               at: cachedSnapshot,
               patterns: config.patterns,
               fileManager: fileManager
           ) || spec.missingPaths(in: cachedSnapshot, fileManager: fileManager).isEmpty {
            return 0
        }

        guard let estimate = spec.estimatedDownloadBytes else { return nil }
        guard !force else { return estimate }
        let reclaimableBytes = reclaimableLocalBytes(
            in: modelDir,
            onFileSystemContaining: hubCacheURL,
            fileManager: fileManager
        )
        return max(0, estimate - reclaimableBytes)
    }

    static func reclaimableLocalBytes(
        in modelDir: URL,
        onFileSystemContaining hubCacheURL: URL,
        fileManager: FileManager = .default
    ) -> Int64 {
        guard fileManager.fileExists(atPath: modelDir.path),
              let modelVolume = try? modelDir.resourceValues(forKeys: [.volumeIdentifierKey]).volumeIdentifier,
              let hubPath = existingPath(for: hubCacheURL, fileManager: fileManager),
              let hubVolume = try? hubPath.resourceValues(forKeys: [.volumeIdentifierKey]).volumeIdentifier,
              modelVolume.isEqual(hubVolume),
              let enumerator = fileManager.enumerator(
                at: modelDir,
                includingPropertiesForKeys: [
                    .isRegularFileKey,
                    .isSymbolicLinkKey,
                    .fileAllocatedSizeKey,
                    .totalFileAllocatedSizeKey,
                ],
                options: [.skipsPackageDescendants]
              ) else {
            return 0
        }

        var total: Int64 = 0
        for case let fileURL as URL in enumerator {
            guard let values = try? fileURL.resourceValues(forKeys: [
                .isRegularFileKey,
                .isSymbolicLinkKey,
                .fileAllocatedSizeKey,
                .totalFileAllocatedSizeKey,
            ]),
            values.isRegularFile == true,
            values.isSymbolicLink != true else {
                continue
            }
            let allocated = values.totalFileAllocatedSize ?? values.fileAllocatedSize ?? 0
            let byteCount = Int64(max(0, allocated))
            total = total > Int64.max - byteCount ? Int64.max : total + byteCount
        }
        return total
    }

    static func check(
        spec: ManagedModelSpec,
        modelDir: URL,
        force: Bool = false,
        estimatedDownloadBytesOverride: Int64? = nil,
        hubCacheURL: URL? = nil,
        fileManager: FileManager = .default,
        warn: (String) -> Void
    ) throws {
        let hubCache = try HubSnapshot.resolvedDownloadBase(
            requested: hubCacheURL,
            fileManager: fileManager
        )
        let modelStoreParent = modelDir.deletingLastPathComponent()
        try? fileManager.createDirectory(at: modelStoreParent, withIntermediateDirectories: true)

        let estimatedDownloadBytes = estimatedDownloadBytesOverride ?? estimatedDownloadBytes(
            for: spec,
            modelDir: modelDir,
            force: force,
            hubCacheURL: hubCache,
            fileManager: fileManager
        )

        let warnings = try evaluate(
            modelID: spec.id,
            estimatedDownloadBytes: estimatedDownloadBytes,
            hubCacheURL: hubCache,
            hubCacheAvailableBytes: availableBytes(onFileSystemContaining: hubCache, fileManager: fileManager),
            modelStoreURL: modelStoreParent,
            modelStoreAvailableBytes: availableBytes(onFileSystemContaining: modelStoreParent, fileManager: fileManager)
        )
        warnings.forEach(warn)
    }

    static func evaluate(
        modelID: String,
        estimatedDownloadBytes: Int64?,
        hubCacheURL: URL,
        hubCacheAvailableBytes: Int64?,
        modelStoreURL: URL,
        modelStoreAvailableBytes: Int64?
    ) throws -> [String] {
        var warnings: [String] = []

        if let modelStoreAvailableBytes, modelStoreAvailableBytes < minimumModelStoreBytes {
            throw ValidationError(
                """
                Not enough free disk space to link \(modelID) into the mere.run model store.
                Model store: \(modelStoreURL.path)
                Available: \(formatBytes(modelStoreAvailableBytes))
                Free space or set MERERUN_MODELS_DIR=/Volumes/Models/mere.run before retrying.
                """
            )
        }

        guard let hubCacheAvailableBytes else {
            warnings.append("Could not read free disk space for Hugging Face cache at \(hubCacheURL.path).")
            return warnings
        }

        guard let estimatedDownloadBytes else {
            if hubCacheAvailableBytes < lowHeadroomWarningBytes {
                warnings.append(
                    "Hugging Face cache has only \(formatBytes(hubCacheAvailableBytes)) free at \(hubCacheURL.path); this model does not publish a size estimate yet."
                )
            }
            return warnings
        }

        let requiredBytes = requiredBytes(estimatedDownloadBytes: estimatedDownloadBytes) ?? estimatedDownloadBytes
        if hubCacheAvailableBytes < requiredBytes {
            throw ValidationError(
                """
                Not enough free disk space to pull \(modelID).
                Hugging Face cache: \(hubCacheURL.path)
                Available: \(formatBytes(hubCacheAvailableBytes))
                Estimated required: \(formatBytes(requiredBytes)) (\(formatBytes(estimatedDownloadBytes)) model plus safety margin)

                Free space, remove old models with `mere.run model remove`, or move the cache/model store before retrying:
                  export MERERUN_HUB_CACHE=/Volumes/Models/huggingface
                  export MERERUN_MODELS_DIR=/Volumes/Models/mere.run
                """
            )
        }

        let remaining = hubCacheAvailableBytes - estimatedDownloadBytes
        if remaining < lowHeadroomWarningBytes {
            warnings.append(
                "After pulling \(modelID), the Hugging Face cache volume may have only about \(formatBytes(remaining)) free. Cache: \(hubCacheURL.path)"
            )
        }

        return warnings
    }

    static func availableBytes(
        onFileSystemContaining url: URL,
        fileManager: FileManager = .default
    ) -> Int64? {
        guard let existing = existingPath(for: url, fileManager: fileManager),
              let attrs = try? fileManager.attributesOfFileSystem(forPath: existing.path),
              let free = attrs[.systemFreeSize] as? NSNumber else {
            return nil
        }
        return free.int64Value
    }

    private static func existingPath(for url: URL, fileManager: FileManager) -> URL? {
        var candidate = url.standardizedFileURL
        while true {
            if fileManager.fileExists(atPath: candidate.path) {
                return candidate
            }
            let parent = candidate.deletingLastPathComponent()
            if parent.path == candidate.path {
                return nil
            }
            candidate = parent
        }
    }

    static func formatBytes(_ bytes: Int64) -> String {
        ByteCountFormatter.string(fromByteCount: bytes, countStyle: .file)
    }
}
