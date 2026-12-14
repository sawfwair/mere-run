import Foundation
import XCTest
@testable import MereRunCore

final class Wan2ResourcesTests: MereRunCoreTestCase {
    func testValidConvertedRootLoadsTypedConfiguration() throws {
        let root = try TestFileSystem.makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }
        try writeValidRoot(root)

        let resources = Wan2Resources(rootURL: root)
        XCTAssertTrue(resources.validate().isEmpty)
        let config = try resources.loadConfiguration()
        XCTAssertEqual(config.modelType, "ti2v")
        XCTAssertEqual(config.dim, 3_072)
        XCTAssertEqual(config.numLayers, 30)
        XCTAssertEqual(config.vaeZDim, 48)
    }

    func testValidationReportsEveryMissingAsset() throws {
        let root = try TestFileSystem.makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }

        XCTAssertEqual(
            Set(Wan2Resources(rootURL: root).validate().map(\.lastPathComponent)),
            Set(["config.json", "model.safetensors", "t5_encoder.safetensors", "tokenizer.json", "vae.safetensors"])
        )
    }

    func testConfigurationRejectsNonTI2VArchitecture() throws {
        let root = try TestFileSystem.makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }
        try writeValidRoot(root, modelType: "t2v")

        XCTAssertThrowsError(try Wan2Resources(rootURL: root).loadConfiguration()) { error in
            XCTAssertTrue(error.localizedDescription.contains("model_type must be ti2v"))
        }
    }

    func testManagedCatalogUsesPinnedConvertedSnapshot() throws {
        let spec = try XCTUnwrap(ManagedModelCatalog.spec(for: Wan2Resources.modelID))
        XCTAssertEqual(spec.modelID, .wan22TI2V5BMLX)
        XCTAssertEqual(spec.validationKind, .wan22TI2VMLX)
        XCTAssertEqual(spec.hubFallback?.repoId, Wan2Resources.managedRepoID)
        XCTAssertEqual(spec.hubFallback?.revision, Wan2Resources.managedRevision)
        XCTAssertFalse(spec.runtimeAutoDownloadAllowed)
    }

    func testManifestTemplateDeclaresWanVideoRuntime() {
        let manifest = MereRunModelManifest.template(
            for: .wan22TI2V5BMLX,
            createdAt: Date(timeIntervalSince1970: 0)
        )
        XCTAssertEqual(manifest.id, Wan2Resources.modelID)
        XCTAssertEqual(manifest.engine, .wanVideo)
        XCTAssertEqual(manifest.family, .video)
        XCTAssertEqual(manifest.variant, .base)
        XCTAssertEqual(manifest.precision, .bf16)
        XCTAssertEqual(manifest.defaults?.steps, 40)
        XCTAssertEqual(manifest.defaults?.cfg, 5.0)
        XCTAssertEqual(manifest.defaults?.sigmaShift, 5.0)
    }

    func testDreamXCausalModelPinsConvertedWeightsAndDeclaresWanCompanion() throws {
        let spec = try XCTUnwrap(ManagedModelCatalog.spec(for: Wan2DreamXCausalResources.modelID))
        XCTAssertEqual(spec.modelID, .dreamXWorld5BARMLX)
        XCTAssertEqual(spec.validationKind, .dreamXCausalMLX)
        let snapshot = try XCTUnwrap(spec.hubFallback)
        XCTAssertEqual(snapshot.repoId, "Sawfwair/DreamX-World-5B-AR-MLX")
        XCTAssertNotNil(snapshot.revision.range(of: "^[0-9a-f]{40}$", options: .regularExpression))
        XCTAssertEqual(snapshot.patterns, ["LICENSE", "LICENSE-APACHE", "README.md", "model.safetensors"])
        XCTAssertFalse(spec.runtimeAutoDownloadAllowed)
        XCTAssertEqual(spec.companionModelIDs, [Wan2Resources.modelID])

        let manifest = MereRunModelManifest.template(
            for: .dreamXWorld5BARMLX,
            createdAt: Date(timeIntervalSince1970: 0)
        )
        XCTAssertEqual(manifest.engine, .wanVideo)
        XCTAssertEqual(manifest.precision, .bf16)
        XCTAssertEqual(manifest.components?.transformer, .local(path: "."))
        let wan = MereRunModelManifest.ComponentRef.model(modelID: Wan2Resources.modelID, path: ".")
        XCTAssertEqual(manifest.components?.tokenizer, wan)
        XCTAssertEqual(manifest.components?.textEncoder, wan)
        XCTAssertEqual(manifest.components?.vae, wan)
        XCTAssertEqual(manifest.sources, [
            .init(role: "primary", repository: snapshot.repoId, revision: snapshot.revision),
            .init(
                role: "upstream_reference",
                repository: Wan2DreamXCausalResources.upstreamRepoID,
                revision: Wan2DreamXCausalResources.upstreamRevision
            ),
        ])
        XCTAssertEqual(manifest.defaults?.steps, 4)
        XCTAssertEqual(manifest.defaults?.cfg, 1)
    }

    func testDreamXCausalResourcesRequireConvertedWeights() throws {
        let root = try TestFileSystem.makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let resources = Wan2DreamXCausalResources(rootURL: root)
        XCTAssertEqual(resources.validate().map(\.lastPathComponent), ["model.safetensors"])
        try TestFileSystem.writeFile(resources.weightsURL, contents: Data())
        XCTAssertTrue(resources.validate().isEmpty)

        let id = Wan2DreamXCausalResources.modelID
        _ = try MereRunModelManifest.writeTemplateIfKnown(modelId: id, to: root)
        let report = MereRunModelValidator.validate(modelRoot: root, expectedModelID: id)
        XCTAssertEqual(report.errors, [])
        let resolver = ModelComponentResolver(modelRootURL: root, manifest: report.manifest)
        let transformer = try resolver.resolveDirectory(for: .transformer, fallbackLocalPath: "transformer")
        XCTAssertEqual(transformer.directoryURL.path, root.resolvingSymlinksInPath().path)
    }

    private func writeValidRoot(_ root: URL, modelType: String = "ti2v") throws {
        let config = """
        {
          "model_type": "\(modelType)",
          "model_version": "2.2",
          "patch_size": [1, 2, 2],
          "text_len": 512,
          "in_dim": 48,
          "dim": 3072,
          "ffn_dim": 14336,
          "text_dim": 4096,
          "out_dim": 48,
          "num_heads": 24,
          "num_layers": 30,
          "vae_stride": [4, 16, 16],
          "vae_z_dim": 48,
          "sample_shift": 5.0,
          "sample_steps": 40,
          "sample_guide_scale": 5.0,
          "sample_fps": 24,
          "frame_num": 81,
          "max_area": 901120
        }
        """
        try TestFileSystem.writeFile(root.appendingPathComponent("config.json"), contents: Data(config.utf8))
        for filename in ["model.safetensors", "t5_encoder.safetensors", "tokenizer.json", "vae.safetensors"] {
            try TestFileSystem.writeFile(root.appendingPathComponent(filename), contents: Data())
        }
    }
}
