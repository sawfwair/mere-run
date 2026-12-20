import Foundation
@testable import MereRunCore
import XCTest

final class FLiToResourcesTests: XCTestCase {
    func testCatalogInstallsOneResearchStudentAndOnlyItsInferenceDependencies() throws {
        XCTAssertEqual(FLiToResources.defaultModelID, "image-3d-flito-1step")
        XCTAssertEqual(FLiToVariant.allCases.map(\.steps), [1, 4, 4])
        XCTAssertEqual(Set(FLiToVariant.allCases.map(\.generator.sha256)).count, 3)
        for variant in FLiToVariant.allCases {
            let id = try XCTUnwrap(ModelResolver.ModelID(rawValue: variant.modelID))
            let spec = try XCTUnwrap(ManagedModelCatalog.spec(for: id.rawValue))
            XCTAssertEqual(spec.category, .image3D)
            XCTAssertEqual(spec.installShape, .structuredRoot)
            XCTAssertTrue(spec.usesPinnedGeometryArtifacts)
            XCTAssertFalse(spec.requiresManagedConversion)
            XCTAssertFalse(spec.runtimeAutoDownloadAllowed)
            XCTAssertNotNil(spec.usageRestriction)
            XCTAssertEqual(spec.hubFallback?.repoId, "apple/FLiTo")
            XCTAssertEqual(spec.hubFallback?.revision.count, 40)
            XCTAssertEqual(spec.hubFallback?.patterns.filter { $0.hasSuffix(".ckpt") }, ["\(variant.rawValue).ckpt"])
            XCTAssertEqual(spec.mountedHubFallbacks.map(\.hubFallback.repoId), [
                "facebook/dinov2-with-registers-large", "microsoft/TRELLIS-image-large"
            ])
            XCTAssertEqual(variant.artifacts.map(\.filename), [
                "\(variant.rawValue).ckpt", "LICENSE", "dependencies/dinov2/model.safetensors",
                "dependencies/trellis-image-large/ckpts/ss_dec_conv3d_16l8_fp16.safetensors"
            ])
            XCTAssertTrue(variant.artifacts.allSatisfy { $0.byteCount > 0 && $0.sha256.count == 64 })
            XCTAssertEqual(spec.estimatedDownloadBytes, variant.artifacts.reduce(Int64(0)) { $0 + $1.byteCount })
            XCTAssertEqual(spec.defaultCLICommands, ["vision image-to-3d-flito"])
            let manifest = MereRunModelManifest.template(for: id)
            XCTAssertEqual(manifest.engine, .flito)
            XCTAssertEqual(manifest.family, .threeD)
            XCTAssertEqual(Set(manifest.supports ?? []), [.imageTo3D, .gaussianSplatting, .meshGeneration])
        }
    }

    func testExplicitDirectoryCannotSelectAnArbitraryStudentOrLoadUnpinnedBytes() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "flito-root-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: root) }
        let variant = FLiToVariant.fourStepDMD
        let spec = try XCTUnwrap(ManagedModelCatalog.spec(for: variant.modelID))
        let file = root.appending(path: variant.generator.filename)
        try Data([1, 2, 3]).write(to: file)
        XCTAssertFalse(spec.isManagedRuntimeReady(root))
        XCTAssertEqual(spec.validationMessages(in: root).count, 4)
        for path in [root.path, file.path] {
            do {
                _ = try await FLiToResources.resolve(requestedModel: path)
                XCTFail("An unpinned generator should not be loaded")
            } catch let error as ModelArtifactVerificationError {
                XCTAssertEqual(error, .sizeMismatch(path: file.path, expected: variant.generator.byteCount, actual: 3))
            }
        }
        try Data().write(to: root.appending(path: FLiToVariant.oneStep.generator.filename))
        do {
            _ = try await FLiToResources.resolve(requestedModel: root.path)
            XCTFail("Expected multiple checkpoint rejection")
        } catch FLiToResourceError.ambiguousCheckpoint(let path) {
            XCTAssertEqual(path, root.path)
        }
    }
}
