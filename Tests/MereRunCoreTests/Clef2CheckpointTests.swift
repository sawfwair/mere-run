#if os(macOS)
import Darwin
import Foundation
import MereRunAdmission
@testable import MereRunCore
import MereRunTextUtilities
import MLX
import XCTest

/// Run the requests from scripts/reference-parity/qualify_clef2.py with a single resident checkpoint.
final class Clef2CheckpointTests: MereRunCoreTestCase {
    private struct Receipt: Encodable {
        let bits: Int
        let peakMLXBytes: Int
        let peakPhysicalFootprintBytes: UInt64
        let elapsedSeconds: Double
        let cases: [String: ClefDecisionResponse]
    }

    func testDecisionSuiteOnGPUWhenProvided() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["MERERUN_TEST_MLX_DEVICE"] == "gpu", let model = env["MERERUN_TEST_CLEF2_ROOT"],
              let input = env["MERERUN_TEST_CLEF2_REQUESTS"], let output = env["MERERUN_TEST_CLEF2_OUTPUT"] else {
            throw XCTSkip("Set the Clef 2 GPU qualification environment to run the checkpoint suite.")
        }
        let root = URL(fileURLWithPath: model), directory = URL(fileURLWithPath: input)
        let files = try FileManager.default.contentsOfDirectory(atPath: input).filter { $0.hasSuffix(".request.json") }.sorted()
        XCTAssertFalse(files.isEmpty)
        let coordinator = MachineInferenceCoordinator(stateDirectory:
            MereRunModelPaths.applicationSupportBase.appendingPathComponent("admission", isDirectory: true))
        let lease = try await coordinator.acquire(.init(label: "Clef 2 qualification", resourceClass: .large))
        defer { lease.release() }
        XCTAssertTrue(ClefCatalog.validate(root: root).isEmpty)
        let bits = try ClefResources(root: root).configuration().backbone.quantization?.bits ?? 16
        let originalLimit = Memory.cacheLimit
        Memory.cacheLimit = 2 * 1_024 * 1_024 * 1_024
        defer { Memory.cacheLimit = originalLimit }
        Memory.peakMemory = 0
        let started = Date()
        let operation = try ClefDecisionOperation(root: root, modelID: Clef2Catalog.modelID)
        defer { operation.unload() }
        var outputs: [String: ClefDecisionResponse] = [:]
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        for file in files {
            let data = try Data(contentsOf: directory.appending(path: file))
            let request = try ClefDecisionRequest.decode(data)
            outputs[String(file.dropLast(".request.json".count))] = try operation.predict(request)
            var footprint = rusage_info_v4()
            let status = withUnsafeMutablePointer(to: &footprint) { pointer in
                pointer.withMemoryRebound(to: rusage_info_t?.self, capacity: 1) {
                    proc_pid_rusage(getpid(), RUSAGE_INFO_V4, $0)
                }
            }
            XCTAssertEqual(status, 0)
            let receipt = Receipt(bits: bits, peakMLXBytes: Memory.peakMemory,
                                  peakPhysicalFootprintBytes: footprint.ri_lifetime_max_phys_footprint,
                                  elapsedSeconds: Date().timeIntervalSince(started), cases: outputs)
            try encoder.encode(receipt).write(to: URL(fileURLWithPath: output), options: .atomic)
        }
    }
}
#endif
