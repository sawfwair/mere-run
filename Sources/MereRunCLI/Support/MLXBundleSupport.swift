import ArgumentParser
import Foundation
import MereRunEnvironment
import MereRunCore

#if canImport(Darwin)
  import Darwin
  import CryptoKit
#endif

enum MLXBundleSupport {
  #if os(Linux)
    static func ensureAvailable(quiet _: Bool) throws {}
  #else
    private static let bundleName = "mlx-swift_Cmlx.bundle"
    private static let stampName = "default.metallib.version"
    // Compatibility for the shipped artifact predating binary-bound stamps.
    // A copied legacy sidecar must not bless an independently generated binary.
    static let legacyMetallibSHA256 = "64431ed485178f63a8dc870c8231ba021090c3356218c607a726821a7b6abb82"

    struct MetallibProvenance: Equatable {
      let coreVersion: String
      let coreRevision: String
      let upstreamTag: String
      let upstreamRevision: String
      let swiftRevision: String
      let kernelSourcesSHA256: String
      let metalLanguageVersion: String
      let macOSDeploymentTarget: String
    }

    struct MetallibMismatch: Equatable {
      let field: String
      let stamped: String
      let expected: String
    }

    static let expectedProvenance = MetallibProvenance(
      coreVersion: "0.32.5",
      coreRevision: "496e352598a1efe5fdb40914ddf71dc88c394d6c",
      upstreamTag: "v0.32.5",
      upstreamRevision: "cfc675e9e59cb6ee29a647cf8fe87ef844eff879",
      swiftRevision: "c10dd6afe7d0923e2dfc9e8eeeeb6828b26b6fc9",
      kernelSourcesSHA256: "461976ae21316570ecc2ac154423938bf293adc414b7224f6d17a26ab0999fdc",
      metalLanguageVersion: "3.2",
      macOSDeploymentTarget: "15.0"
    )

    /// Relationship between a bundle's metallib version stamp
    /// (`default.metallib.version`, written by scripts/build_mlx_metallib.sh)
    /// and the exact MLX dependency graph this binary was compiled against.
    /// `swift build` never regenerates the metallib, so a leftover library
    /// from an older mlx-swift silently corrupts inference.
    enum MetallibStamp: Equatable {
      case matched
      case unstamped(missingFields: [String])
      case mismatched([MetallibMismatch])
    }

    static func ensureAvailable(quiet: Bool) throws {
      try validateLinkedRuntime()

      let execDir = executableDirectory()
      if isInsideAppBundle(execDir) {
        try validateAppBundle(executableDir: execDir, allowMismatch: mismatchOverrideEnabled)
        return
      }

      let destBundleURL = execDir.appendingPathComponent(bundleName, isDirectory: true)

      if hasMetallib(destBundleURL) {
        try validateAndFinish(
          bundleURL: destBundleURL,
          executableDir: execDir,
          quiet: quiet,
          justInstalled: false
        )
        return
      }

      let flatResourcesURL = execDir.appendingPathComponent("Resources", isDirectory: true)
      if hasMetallib(resourcesURL: flatResourcesURL) {
        try validateFlatResources(
          resourcesURL: flatResourcesURL,
          executableDir: execDir,
          quiet: quiet
        )
        return
      }

      // No usable bundle next to the executable (missing entirely, or a
      // husk without a metallib inside): copy one in, preferring candidates
      // whose stamp matches this binary.
      if let source = locateCandidateBundle(executableDir: execDir) {
        if try installBundle(from: source, to: destBundleURL), !quiet {
          CLIStderr.write(
            "[mererun] Installed \(bundleName) for mlx-swift Metal shaders (from \(source.path)).\n"
          )
        }
        try validateAndFinish(
          bundleURL: destBundleURL,
          executableDir: execDir,
          quiet: quiet,
          justInstalled: true
        )
        return
      }

      if ProcessInfo.processInfo.environment["DYLD_FRAMEWORK_PATH"] != nil {
        if !quiet {
          CLIStderr.write(
            "[mererun] warning: \(bundleName) not found near executable; relying on DYLD_FRAMEWORK_PATH.\n"
          )
        }
        return
      }

      throw ValidationError(
        """
        Missing mlx-swift Metal shaders (\(bundleName) or Resources/default.metallib).

        `swift build` does not generate the Metal kernel library. Build a
        stamped one from the current mlx-swift checkout, then rerun:

          scripts/build_mlx_metallib.sh

        (Run `swift package resolve` first if .build/checkouts/mlx-swift
        is missing.)
        """
      )
    }

    /// Whether the executable ships inside a macOS app, such as
    /// `MereRun.app/Contents/Helpers`.
    static func isInsideAppBundle(_ executableDir: URL) -> Bool {
      let components = executableDir.standardizedFileURL.pathComponents
      return zip(components, components.dropFirst()).contains { parent, child in
        parent.hasSuffix(".app") && child == "Contents"
      }
    }

    /// Checks the Metal libraries that ship in an app without changing them.
    /// A write would break the app's code signature, and macOS can block it
    /// until someone answers a permission prompt. Packaging owns these files,
    /// so a wrong library is an error here instead of something to repair.
    static func validateAppBundle(executableDir: URL, allowMismatch: Bool) throws {
      let candidates = [
        executableDir.appendingPathComponent("\(bundleName)/Contents/Resources", isDirectory: true),
        executableDir.appendingPathComponent("Resources", isDirectory: true),
      ]
      guard let resourcesURL = candidates.first(where: hasMetallib(resourcesURL:)) else {
        throw appBundleError("The Metal library is missing.", location: executableDir)
      }

      var problems: [String] = []
      switch stampStatus(resourcesURL: resourcesURL) {
      case .matched:
        break
      case .unstamped(let missingFields):
        problems.append("missing stamp fields: \(missingFields.joined(separator: ", "))")
      case .mismatched(let mismatches):
        problems.append(mismatchSummary(mismatches))
      }

      // MLX loads these copies before the bundle's own library, so each one
      // that exists must hold the kernels validated above.
      let library = resourcesURL.appendingPathComponent("default.metallib", isDirectory: false)
      let fm = FileManager.default
      for copy in compatibilityMetallibURLs(executableDir: executableDir)
      where fm.fileExists(atPath: copy.path)
        && !fm.contentsEqual(atPath: library.path, andPath: copy.path)
      {
        problems.append("\(copy.path) differs from \(library.path)")
      }

      guard !problems.isEmpty else { return }
      let summary = problems.joined(separator: "; ")
      guard allowMismatch else {
        throw appBundleError(summary, location: resourcesURL)
      }
      CLIStderr.write(
        "[mererun] WARNING: running with an unverified MLX metallib (\(summary)) because MERERUN_ALLOW_METALLIB_MISMATCH=1. Expect corrupted output.\n"
      )
    }

    static func validateFlatResources(
      resourcesURL: URL,
      executableDir: URL,
      quiet _: Bool
    ) throws {
      switch stampStatus(resourcesURL: resourcesURL) {
      case .matched:
        try installCompatibilityMetallibs(resourcesURL: resourcesURL, executableDir: executableDir)
        return

      case .unstamped(let missingFields):
        // Provenance unknown — an unstamped flat copy is exactly how the
        // pre-stamping era's stale libraries survive purges of the Cmlx
        // bundle. Self-heal from a stamp-matched candidate when one
        // exists (the vendored bundle usually does) instead of running
        // on a library that may silently corrupt output.
        if let replacement = locateCandidateBundle(executableDir: executableDir, matchedOnly: true)
        {
          try installCompatibilityMetallibs(bundleURL: replacement, executableDir: executableDir)
          CLIStderr.write(
            "[mererun] Replaced unstamped MLX metallib in \(resourcesURL.path) with stamped copy from \(replacement.path).\n"
          )
          return
        }
        if mismatchOverrideEnabled {
          CLIStderr.write(
            "[mererun] WARNING: running with an incomplete MLX metallib stamp (missing \(missingFields.joined(separator: ", "))) because MERERUN_ALLOW_METALLIB_MISMATCH=1. Expect corrupted output.\n"
          )
          return
        }
        throw unstampedError(location: resourcesURL, missingFields: missingFields)

      case .mismatched(let mismatches):
        if let replacement = locateCandidateBundle(executableDir: executableDir, matchedOnly: true)
        {
          try installCompatibilityMetallibs(bundleURL: replacement, executableDir: executableDir)
          CLIStderr.write(
            "[mererun] Replaced stale MLX metallib (\(mismatchSummary(mismatches))) with matching copy from \(replacement.path).\n"
          )
          return
        }

        if mismatchOverrideEnabled {
          CLIStderr.write(
            "[mererun] WARNING: running with a mismatched MLX metallib (\(mismatchSummary(mismatches))) because MERERUN_ALLOW_METALLIB_MISMATCH=1. Expect corrupted output.\n"
          )
          return
        }

        throw mismatchError(location: resourcesURL, mismatches: mismatches)
      }
    }

    private static func validateAndFinish(
      bundleURL: URL,
      executableDir: URL,
      quiet: Bool,
      justInstalled: Bool
    ) throws {
      switch stampStatus(bundleURL: bundleURL) {
      case .matched:
        try installCompatibilityMetallibs(bundleURL: bundleURL, executableDir: executableDir)

      case .unstamped(let missingFields):
        // Same self-heal as the flat-Resources path: prefer a
        // stamp-matched candidate over a bundle of unknown provenance.
        if !justInstalled,
          let replacement = locateCandidateBundle(executableDir: executableDir, matchedOnly: true)
        {
          if try installBundle(from: replacement, to: bundleURL, repairing: true) {
            CLIStderr.write(
              "[mererun] Replaced unstamped MLX metallib bundle with stamped copy from \(replacement.path).\n"
            )
          }
          try installCompatibilityMetallibs(bundleURL: bundleURL, executableDir: executableDir)
          return
        }
        guard mismatchOverrideEnabled else {
          throw unstampedError(location: bundleURL, missingFields: missingFields)
        }
        CLIStderr.write(
          "[mererun] WARNING: running with an incomplete MLX metallib stamp (missing \(missingFields.joined(separator: ", "))) because MERERUN_ALLOW_METALLIB_MISMATCH=1. Expect corrupted output.\n"
        )
        try installCompatibilityMetallibs(bundleURL: bundleURL, executableDir: executableDir)

      case .mismatched(let mismatches):
        if !justInstalled,
          let replacement = locateCandidateBundle(executableDir: executableDir, matchedOnly: true)
        {
          if try installBundle(from: replacement, to: bundleURL, repairing: true) {
            CLIStderr.write(
              "[mererun] Replaced stale MLX metallib (\(mismatchSummary(mismatches))) with matching copy from \(replacement.path).\n"
            )
          }
          try installCompatibilityMetallibs(bundleURL: bundleURL, executableDir: executableDir)
          return
        }

        if mismatchOverrideEnabled {
          CLIStderr.write(
            "[mererun] WARNING: running with a mismatched MLX metallib (\(mismatchSummary(mismatches))) because MERERUN_ALLOW_METALLIB_MISMATCH=1. Expect corrupted output.\n"
          )
          try installCompatibilityMetallibs(bundleURL: bundleURL, executableDir: executableDir)
          return
        }

        throw mismatchError(location: bundleURL, mismatches: mismatches)
      }
    }

    private static var mismatchOverrideEnabled: Bool {
      MereRunEnvironmentSwitch.isEnabled("MERERUN_ALLOW_METALLIB_MISMATCH", default: false)
    }

    private static func validateLinkedRuntime() throws {
      guard let linked = MLXRuntimeVersion.coreVersion.flatMap(normalizedVersion) else {
        throw ValidationError(
          "Unable to read the linked MLX core version; refusing to load an unvalidatable Metal library."
        )
      }
      guard linked == expectedProvenance.coreVersion else {
        throw ValidationError(
          """
          MLX runtime provenance mismatch.

            linked mlx core: \(linked)
            compiled expectation: \(expectedProvenance.coreVersion)

          Resolve the pinned dependencies and rebuild mere.run.
          """
        )
      }
    }

    static func stampStatus(bundleURL: URL) -> MetallibStamp {
      let resourcesURL =
        bundleURL
        .appendingPathComponent("Contents", isDirectory: true)
        .appendingPathComponent("Resources", isDirectory: true)
      return stampStatus(resourcesURL: resourcesURL)
    }

    private static func stampStatus(resourcesURL: URL) -> MetallibStamp {
      let stampURL = resourcesURL.appendingPathComponent(stampName, isDirectory: false)
      guard let contents = try? String(contentsOf: stampURL, encoding: .utf8) else {
        return .unstamped(missingFields: [stampName])
      }
      let status = stampStatus(contents: contents)
      guard status == .matched else { return status }
      let library = resourcesURL.appendingPathComponent("default.metallib")
      guard let bytes = try? Data(contentsOf: library, options: .mappedIfSafe) else {
        return .unstamped(missingFields: ["default.metallib"])
      }
      let expected = stampField("metallib-sha256", in: contents) ?? legacyMetallibSHA256
      let actual = SHA256.hash(data: bytes).map { String(format: "%02x", $0) }.joined()
      return actual == expected ? .matched : .mismatched([
        MetallibMismatch(field: "metallib-sha256", stamped: actual, expected: expected)
      ])
    }

    static func stampStatus(contents: String) -> MetallibStamp {
      let fields = [
        ("mlx-core-version", stampField("mlx-core-version", in: contents)),
        ("mlx-core-revision", stampField("mlx-core-revision", in: contents)),
        ("mlx-upstream-tag", stampField("mlx-upstream-tag", in: contents)),
        ("mlx-upstream-revision", stampField("mlx-upstream-revision", in: contents)),
        ("mlx-swift-revision", stampField("mlx-swift-revision", in: contents)),
        ("kernel-sources-sha256", stampField("kernel-sources-sha256", in: contents)),
        ("metal-language-version", stampField("metal-language-version", in: contents)),
        ("macos-deployment-target", stampField("macos-deployment-target", in: contents)),
      ]
      let missingFields = fields.compactMap { field, value in
        value == nil ? field : nil
      }
      guard missingFields.isEmpty,
        let coreVersion = fields[0].1,
        let coreRevision = fields[1].1,
        let upstreamTag = fields[2].1,
        let upstreamRevision = fields[3].1,
        let swiftRevision = fields[4].1,
        let kernelSourcesSHA256 = fields[5].1,
        let metalLanguageVersion = fields[6].1,
        let macOSDeploymentTarget = fields[7].1
      else {
        return .unstamped(missingFields: missingFields)
      }

      let stamped = MetallibProvenance(
        coreVersion: coreVersion,
        coreRevision: coreRevision,
        upstreamTag: upstreamTag,
        upstreamRevision: upstreamRevision,
        swiftRevision: swiftRevision,
        kernelSourcesSHA256: kernelSourcesSHA256,
        metalLanguageVersion: metalLanguageVersion,
        macOSDeploymentTarget: macOSDeploymentTarget
      )
      let expected = expectedProvenance
      let comparisons = [
        ("mlx-core-version", stamped.coreVersion, expected.coreVersion),
        ("mlx-core-revision", stamped.coreRevision, expected.coreRevision),
        ("mlx-upstream-tag", stamped.upstreamTag, expected.upstreamTag),
        ("mlx-upstream-revision", stamped.upstreamRevision, expected.upstreamRevision),
        ("mlx-swift-revision", stamped.swiftRevision, expected.swiftRevision),
        ("kernel-sources-sha256", stamped.kernelSourcesSHA256, expected.kernelSourcesSHA256),
        ("metal-language-version", stamped.metalLanguageVersion, expected.metalLanguageVersion),
        ("macos-deployment-target", stamped.macOSDeploymentTarget, expected.macOSDeploymentTarget),
      ]
      let mismatches = comparisons.compactMap { field, actual, required in
        actual == required
          ? nil : MetallibMismatch(field: field, stamped: actual, expected: required)
      }
      return mismatches.isEmpty ? .matched : .mismatched(mismatches)
    }

    private static func stampField(_ key: String, in contents: String) -> String? {
      for line in contents.split(separator: "\n") {
        let parts = line.split(separator: ":", maxSplits: 1)
        guard parts.count == 2,
          parts[0].trimmingCharacters(in: .whitespaces) == key
        else {
          continue
        }
        return parts[1].trimmingCharacters(in: .whitespaces)
      }
      return nil
    }

    /// Reduces a version string to its MAJOR.MINOR.PATCH numeric prefix, so
    /// dev-build suffixes ("0.31.1.dev20260115+abc") still compare equal.
    private static func normalizedVersion(_ raw: String) -> String? {
      let numeric = raw.trimmingCharacters(in: .whitespaces).prefix { $0.isNumber || $0 == "." }
      let parts = numeric.split(separator: ".").prefix(3)
      guard !parts.isEmpty else {
        return nil
      }
      return parts.joined(separator: ".")
    }

    private static func unstampedError(location: URL, missingFields: [String]) -> ValidationError {
      ValidationError(
        """
        Incomplete MLX Metal shader provenance.

          missing stamp fields: \(missingFields.joined(separator: ", "))
          location: \(location.path)

        An unstamped metallib may silently corrupt inference. Rebuild the
        exact pinned artifact:

          scripts/build_mlx_metallib.sh

        Emergency override (unsafe): MERERUN_ALLOW_METALLIB_MISMATCH=1
        """
      )
    }

    private static func mismatchError(
      location: URL,
      mismatches: [MetallibMismatch]
    ) -> ValidationError {
      let details = mismatches.map {
        "  \($0.field): \($0.stamped)\n  required: \($0.expected)"
      }.joined(separator: "\n")
      return ValidationError(
        """
        Stale MLX Metal shader library.

        \(details)
          location: \(location.path)

        A mismatched metallib may silently corrupt inference. Rebuild it
        from the exact pinned checkout:

          scripts/build_mlx_metallib.sh

        Emergency override (unsafe): MERERUN_ALLOW_METALLIB_MISMATCH=1
        """
      )
    }

    private static func appBundleError(_ problem: String, location: URL) -> ValidationError {
      ValidationError(
        """
        The MLX Metal shader library in this app is incomplete or damaged.

          \(problem)
          location: \(location.path)

        A mismatched metallib may silently corrupt inference. Reinstall the
        app, or rebuild it with scripts/build_mere_run_app.sh.

        Emergency override (unsafe): MERERUN_ALLOW_METALLIB_MISMATCH=1
        """
      )
    }

    private static func mismatchSummary(_ mismatches: [MetallibMismatch]) -> String {
      mismatches.map { "\($0.field) \($0.stamped) != \($0.expected)" }.joined(separator: "; ")
    }

    private static func hasMetallib(_ bundleURL: URL) -> Bool {
      let resourcesURL =
        bundleURL
        .appendingPathComponent("Contents", isDirectory: true)
        .appendingPathComponent("Resources", isDirectory: true)
      return hasMetallib(resourcesURL: resourcesURL)
    }

    private static func hasMetallib(resourcesURL: URL) -> Bool {
      let metallibURL = resourcesURL.appendingPathComponent("default.metallib", isDirectory: false)
      return FileManager.default.fileExists(atPath: metallibURL.path)
    }

    /// Finds a bundle to copy next to the executable. Preference order:
    /// stamp-matched candidates, then unstamped ones, then mismatched ones
    /// (`matchedOnly` restricts to the first tier, for self-healing).
    private static func locateCandidateBundle(executableDir: URL, matchedOnly: Bool = false) -> URL?
    {
      var firstUnstamped: URL?
      var firstMismatched: URL?

      for candidate in candidateBundleURLs(executableDir: executableDir) {
        guard hasMetallib(candidate) else {
          continue
        }
        switch stampStatus(bundleURL: candidate) {
        case .matched:
          return candidate
        case .unstamped:
          if firstUnstamped == nil { firstUnstamped = candidate }
        case .mismatched:
          if firstMismatched == nil { firstMismatched = candidate }
        }
      }

      return matchedOnly ? nil : (firstUnstamped ?? firstMismatched)
    }

    private static func candidateBundleURLs(executableDir: URL) -> [URL] {
      var urls: [URL] = []
      for candidateDir in bundleInstallCandidates(executableDir: executableDir) {
        urls.append(candidateDir.appendingPathComponent(bundleName, isDirectory: true))
      }
      for root in workspaceRootCandidates(executableDir: executableDir) {
        urls.append(contentsOf: findMlxSwiftBundles(workspaceRoot: root))
      }
      var seen = Set<String>()
      return urls.filter { seen.insert($0.standardizedFileURL.path).inserted }
    }

    private static func compatibilityMetallibURLs(executableDir: URL) -> [URL] {
      let resourcesDir = executableDir.appendingPathComponent("Resources", isDirectory: true)
      return [
        executableDir.appendingPathComponent("mlx.metallib", isDirectory: false),
        resourcesDir.appendingPathComponent("mlx.metallib", isDirectory: false),
        resourcesDir.appendingPathComponent("default.metallib", isDirectory: false),
      ]
    }

    private static func installCompatibilityMetallibs(bundleURL: URL, executableDir: URL) throws {
      let bundleResources =
        bundleURL
        .appendingPathComponent("Contents", isDirectory: true)
        .appendingPathComponent("Resources", isDirectory: true)
      try installCompatibilityMetallibs(resourcesURL: bundleResources, executableDir: executableDir)
    }

    private static func installCompatibilityMetallibs(resourcesURL bundleResources: URL, executableDir: URL) throws {
      let fm = FileManager.default
      let sourceMetallib = bundleResources.appendingPathComponent(
        "default.metallib", isDirectory: false)

      guard fm.fileExists(atPath: sourceMetallib.path) else {
        return
      }

      let resourcesDir = executableDir.appendingPathComponent("Resources", isDirectory: true)
      try fm.createDirectory(at: resourcesDir, withIntermediateDirectories: true)

      for destination in compatibilityMetallibURLs(executableDir: executableDir) {
        try refreshCopy(from: sourceMetallib, to: destination)
      }

      let sourceStamp = bundleResources.appendingPathComponent(stampName, isDirectory: false)
      if fm.fileExists(atPath: sourceStamp.path) {
        try? refreshCopy(
          from: sourceStamp, to: resourcesDir.appendingPathComponent(stampName, isDirectory: false))
      }
    }

    /// Copies `source` over `destination` unless their bytes match. Equal-size
    /// builds can contain different kernels. The copy goes through a temp
    /// file + rename so concurrent CLI startups never observe a torn file.
    static func refreshCopy(from source: URL, to destination: URL) throws {
      let fm = FileManager.default
      if fm.contentsEqual(atPath: source.path, andPath: destination.path) { return }

      let tmp =
        destination
        .deletingLastPathComponent()
        .appendingPathComponent(
          ".\(destination.lastPathComponent).tmp-\(UUID().uuidString)", isDirectory: false)
      try? fm.removeItem(at: tmp)
      do {
        try fm.copyItem(at: source, to: tmp)
        if fm.fileExists(atPath: destination.path) {
          _ = try fm.replaceItemAt(destination, withItemAt: tmp)
        } else {
          try fm.moveItem(at: tmp, to: destination)
        }
      } catch {
        try? fm.removeItem(at: tmp)
        // Tolerate races with a concurrent startup that produced the file.
        if fm.contentsEqual(atPath: source.path, andPath: destination.path) {
          return
        }
        throw error
      }
    }

    /// Startup and repair share a lock. Recheck the winner's stamp under the lock,
    /// then publish a complete directory in one operation for concurrent readers.
    static func installBundle(from source: URL, to destination: URL, repairing: Bool = false) throws -> Bool {
      let fm = FileManager.default
      let lockURL = destination.deletingLastPathComponent().appendingPathComponent(
        ".\(bundleName).install.lock",
        isDirectory: false
      )
      let descriptor = lockURL.path.withCString {
        open($0, O_CREAT | O_RDWR, S_IRUSR | S_IWUSR)
      }
      guard descriptor >= 0 else {
        throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
      }
      defer { close(descriptor) }
      while flock(descriptor, LOCK_EX) != 0 {
        guard errno == EINTR else {
          throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
        }
      }
      defer { flock(descriptor, LOCK_UN) }

      if hasMetallib(destination), !repairing || stampStatus(bundleURL: destination) == .matched {
        return false
      }

      let staged = destination.deletingLastPathComponent()
        .appendingPathComponent(".\(bundleName).tmp-\(UUID().uuidString)", isDirectory: true)
      defer { try? fm.removeItem(at: staged) }
      try fm.copyItem(at: source, to: staged)
      if repairing, stampStatus(bundleURL: staged) != .matched {
        throw ValidationError("Replacement MLX bundle failed validation at \(source.path)")
      }
      if fm.fileExists(atPath: destination.path) {
        guard renamex_np(staged.path, destination.path, UInt32(RENAME_SWAP)) == 0 else {
          throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
        }
      } else {
        try fm.moveItem(at: staged, to: destination)
      }
      return true
    }

    private static func executableDirectory() -> URL {
      // `Bundle.main.executableURL` / `argv[0]` can reflect the *invocation* path (e.g. a symlink in
      // `/usr/local/bin`). `proc_pidpath` gives us the actual on-disk executable path.
      if let execURL = processExecutableURL() {
        return execURL.deletingLastPathComponent()
      }
      if let execURL = Bundle.main.executableURL {
        return execURL.resolvingSymlinksInPath().deletingLastPathComponent()
      }
      let fm = FileManager.default
      let cwd = URL(fileURLWithPath: fm.currentDirectoryPath, isDirectory: true)
      let execURL = URL(fileURLWithPath: CommandLine.arguments[0], relativeTo: cwd)
        .resolvingSymlinksInPath()
      return execURL.deletingLastPathComponent()
    }

    #if canImport(Darwin)
      private static func processExecutableURL() -> URL? {
        // `proc_pidpath` needs a buffer; 4096 is comfortably above typical macOS PATH_MAX.
        var buffer = [CChar](repeating: 0, count: 4096)
        let result = proc_pidpath(getpid(), &buffer, UInt32(buffer.count))
        guard result > 0 else {
          return nil
        }
        let bytes = buffer.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }
        let path = String(decoding: bytes, as: UTF8.self)
        return URL(fileURLWithPath: path).resolvingSymlinksInPath()
      }
    #else
      private static func processExecutableURL() -> URL? { nil }
    #endif

    private static func workspaceRootCandidates(executableDir: URL) -> [URL] {
      let fm = FileManager.default
      let cwd = URL(fileURLWithPath: fm.currentDirectoryPath, isDirectory: true).standardizedFileURL
      let inferred = inferWorkspaceRoot(fromExecutableDir: executableDir)

      var roots: [URL] = ancestry(of: cwd)
      if let inferred {
        roots.append(contentsOf: ancestry(of: inferred))
      }

      var seen = Set<String>()
      return roots.filter { seen.insert($0.standardizedFileURL.path).inserted }
    }

    private static func bundleInstallCandidates(executableDir: URL) -> [URL] {
      var candidates: [URL] = []

      if let invocationPath = apparentInvocationPath() {
        candidates.append(invocationPath.deletingLastPathComponent())
      }

      candidates.append(URL(fileURLWithPath: "/usr/local/bin", isDirectory: true))
      candidates.append(URL(fileURLWithPath: "/opt/homebrew/bin", isDirectory: true))

      var seen = Set<String>([executableDir.standardizedFileURL.path])
      return candidates.filter { seen.insert($0.standardizedFileURL.path).inserted }
    }

    private static func apparentInvocationPath() -> URL? {
      let argument = CommandLine.arguments[0]
      guard !argument.isEmpty else {
        return nil
      }

      let fm = FileManager.default
      if argument.contains("/") {
        let cwd = URL(fileURLWithPath: fm.currentDirectoryPath, isDirectory: true)
        return URL(fileURLWithPath: argument, relativeTo: cwd).standardizedFileURL
      }

      let pathEntries = ProcessInfo.processInfo.environment["PATH"]?.split(separator: ":") ?? []
      for entry in pathEntries {
        let candidate = URL(fileURLWithPath: String(entry), isDirectory: true)
          .appendingPathComponent(argument, isDirectory: false)
        if fm.isExecutableFile(atPath: candidate.path) {
          return candidate.standardizedFileURL
        }
      }

      return nil
    }

    private static func inferWorkspaceRoot(fromExecutableDir executableDir: URL) -> URL? {
      let components = executableDir.standardizedFileURL.pathComponents
      guard let buildIndex = components.lastIndex(of: ".build"), buildIndex > 0 else {
        return nil
      }
      let rootPath = NSString.path(withComponents: Array(components.prefix(buildIndex)))
      return URL(fileURLWithPath: rootPath, isDirectory: true)
    }

    private static func ancestry(of url: URL) -> [URL] {
      var candidates: [URL] = []
      var current = url.standardizedFileURL

      while true {
        candidates.append(current)
        let parent = current.deletingLastPathComponent()
        if parent.path == current.path {
          break
        }
        current = parent
      }

      return candidates
    }

    private static func findMlxSwiftBundles(workspaceRoot: URL) -> [URL] {
      let fm = FileManager.default
      var found: [URL] = []

      let vendoredBundle = workspaceRoot.appendingPathComponent(
        "vendor/mlx-swift_Cmlx.bundle", isDirectory: true)
      if fm.fileExists(atPath: vendoredBundle.path) {
        found.append(vendoredBundle)
      }

      let explicitCandidates: [String] = [
        ".build/xcode/Build/Products/Debug/mlx-swift_Cmlx.bundle",
        ".build/xcode/Build/Products/Release/mlx-swift_Cmlx.bundle",
        ".build/Build/Products/Debug/mlx-swift_Cmlx.bundle",
        ".build/Build/Products/Release/mlx-swift_Cmlx.bundle",
        ".build/DerivedData/Build/Products/Debug/mlx-swift_Cmlx.bundle",
        ".build/DerivedData/Build/Products/Release/mlx-swift_Cmlx.bundle",
      ]

      for relative in explicitCandidates {
        let url = workspaceRoot.appendingPathComponent(relative, isDirectory: true)
        if fm.fileExists(atPath: url.path) {
          found.append(url)
        }
      }

      let buildRoot = workspaceRoot.appendingPathComponent(".build", isDirectory: true)
      var isDir: ObjCBool = false
      guard fm.fileExists(atPath: buildRoot.path, isDirectory: &isDir), isDir.boolValue else {
        return found
      }

      let derivedDataDirs: [URL]
      do {
        derivedDataDirs = try fm.contentsOfDirectory(
          at: buildRoot,
          includingPropertiesForKeys: [.isDirectoryKey],
          options: [.skipsHiddenFiles]
        )
        .filter { $0.lastPathComponent.hasPrefix("DerivedData") }
      } catch {
        derivedDataDirs = []
      }

      for dir in derivedDataDirs {
        let candidates: [URL] = [
          dir.appendingPathComponent(
            "Build/Products/Debug/mlx-swift_Cmlx.bundle", isDirectory: true),
          dir.appendingPathComponent(
            "Build/Products/Release/mlx-swift_Cmlx.bundle", isDirectory: true),
        ]
        for candidate in candidates where fm.fileExists(atPath: candidate.path) {
          found.append(candidate)
        }
      }

      let skipped: Set<String> = [
        "checkouts",
        "SourcePackages",
        "clang-module-cache",
        "ModuleCache.noindex",
        "artifacts",
      ]

      guard
        let enumerator = fm.enumerator(
          at: buildRoot,
          includingPropertiesForKeys: [.isDirectoryKey],
          options: [.skipsHiddenFiles, .skipsPackageDescendants]
        )
      else {
        return found
      }

      for case let url as URL in enumerator {
        if url.lastPathComponent == "mlx-swift_Cmlx.bundle" {
          found.append(url)
        }
        if skipped.contains(url.lastPathComponent),
          (try? url.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true
        {
          enumerator.skipDescendants()
        }
      }

      return found
    }
  #endif
}
