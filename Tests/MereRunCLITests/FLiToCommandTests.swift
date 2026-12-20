import Foundation
import MereRunContract
import MereRunCore
import XCTest
@testable import MereRunCLI

final class FLiToCommandTests: XCTestCase {
    private let command = ["vision", "image-to-3d-flito"]
    private let arguments = ["object.png", "-o", "splats"]

    func testRegistrationDefaultsAndControls() throws {
        XCTAssertTrue(Vision.configuration.subcommands.contains { $0.configuration.commandName == command[1] })
        let defaults = try VisionImageTo3DFLiTo.parse(arguments)
        XCTAssertEqual(defaults.model, FLiToResources.defaultModelID)
        XCTAssertEqual(defaults.seed, 42)
        XCTAssertEqual(defaults.format, .ply)
        XCTAssertFalse(defaults.mesh)
        XCTAssertFalse(defaults.alreadyFramed)
        XCTAssertFalse(defaults.dryRun)
        let path = "/models/flito_4step_mfinit.ckpt"
        let selected = try VisionImageTo3DFLiTo.parse(arguments + [
            "--model", path, "--seed", "0", "--already-framed", "--format", "both", "--mesh", "--dry-run", "--json"
        ])
        XCTAssertEqual(selected.model, path)
        XCTAssertEqual(selected.seed, 0)
        XCTAssertEqual(selected.format, .both)
        XCTAssertTrue(selected.mesh)
        XCTAssertThrowsError(try VisionImageTo3DFLiTo.parse(arguments + ["--format", "bad"]))
        XCTAssertTrue(selected.alreadyFramed)
        XCTAssertTrue(selected.dryRun)
        XCTAssertTrue(selected.json)
        XCTAssertThrowsError(try VisionImageTo3DFLiTo.parse(["object.png"]))
        XCTAssertThrowsError(try VisionImageTo3DFLiTo.parse(arguments + ["--seed", "-1"]))
        XCTAssertThrowsError(try VisionImageTo3DFLiTo.parse(arguments + ["--steps", "7"]))
    }

    func testContractRoutesEachStudentAndAdmitsDryRunWithoutInference() throws {
        let line = command + arguments
        let (capability, report) = try XCTUnwrap(CLICapabilityGate.evaluate(commandLine: line))
        XCTAssertEqual(capability.id, "vision.image-to-3d-flito")
        XCTAssertEqual(capability.output.flag, "--output")
        XCTAssertEqual(report.model, FLiToResources.defaultModelID)
        XCTAssertEqual(report.source, .defaultModel)
        for variant in FLiToVariant.allCases {
            let selected = line + ["--model", variant.modelID, "--already-framed", "--seed", "5"]
            let gate = try XCTUnwrap(CLICapabilityGate.evaluate(commandLine: selected))
            XCTAssertEqual(gate.report.family, "flito")
            XCTAssertEqual(gate.report.model, variant.modelID)
            XCTAssertEqual(try CLICapabilityGate.check(arguments: ["mere.run"] + selected), [])
            XCTAssertEqual(try ModelGuideRegistry.guide(for: variant.modelID).resourceName, "vision-image-to-3d-flito.md")
        }
        XCTAssertEqual(CLIInferenceAdmissionClassifier.request(arguments: ["mere.run"] + line)?.resourceClass, .large)
        XCTAssertNil(CLIInferenceAdmissionClassifier.request(arguments: ["mere.run"] + line + ["--dry-run"]))
    }

    func testCommandRefusesAnExistingDestinationBeforeReadingTheModel() async throws {
        let root = FileManager.default.temporaryDirectory
        var run = try VisionImageTo3DFLiTo.parse(["missing-image.png", "-o", root.path, "--dry-run"])
        do {
            try await run.run()
            XCTFail("Expected existing output rejection")
        } catch {
            XCTAssertTrue(error.localizedDescription.contains("already exists"))
        }
    }

    func testInstalledGateExercisesEachStudentThroughThePublicCommand() throws {
        for variant in FLiToVariant.allCases {
            let spec = try XCTUnwrap(ManagedModelCatalog.spec(for: variant.modelID))
            let plan = try XCTUnwrap(InstalledModelSmokePlans.plan(for: spec, installedIDs: [variant.modelID]))
            XCTAssertEqual(plan.check.requiredModels, [variant.modelID])
            XCTAssertEqual(plan.check.successDetail, "direct true inference: vision image-to-3d-flito")
        }
    }
}
