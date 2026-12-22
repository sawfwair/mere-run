import XCTest
@testable import MereRunCLI
import MereRunCore

final class NemotronDecisionCommandTests: XCTestCase {
    func testDecisionCatalogAndPreflight() throws {
        let id = "text-decide-nemotron-3.5-8b-nvfp4"
        let spec = try XCTUnwrap(ManagedModelCatalog.spec(for: id))
        XCTAssertEqual(spec.validationKind, .nemotronDecision)
        XCTAssertEqual(spec.upstreamRepoId, "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4")
        XCTAssertEqual(spec.upstreamRevision, NemotronDecisionCatalog.revision)
        XCTAssertFalse(spec.runtimeAutoDownloadAllowed)
        XCTAssertEqual(spec.defaultCLICommands, ["text decide"])
        XCTAssertNotNil(InstalledModelSmokePlans.plan(for: spec, installedIDs: [id]))
        let command = try TextDecide.parse(["--model", id, "--input", "-", "--preflight"])
        XCTAssertTrue(command.preflight)
        XCTAssertEqual(command.model, id)
        let args = ["mere.run", "text", "decide", "--model", id]
        XCTAssertNil(CLIInferenceAdmissionClassifier.request(arguments: args + ["--preflight"]))
        XCTAssertNotNil(CLIInferenceAdmissionClassifier.request(arguments: args))
    }
}
