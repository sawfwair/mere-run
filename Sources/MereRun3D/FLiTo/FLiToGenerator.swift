import Foundation
import MediaIO
import MereRunCore
@preconcurrency import MLX

public struct FLiToMeshInfo: Codable, Sendable {
    public let resolution: Int
    public let extraction: String
    public let vertexCount: Int
    public let triangleCount: Int
}

public struct FLiToRunManifest: Codable, Sendable {
    public let schemaVersion: Int
    public let status: String
    public let backend: String
    public let modelID: String
    public let repository: String
    public let revision: String
    public let referenceRevision: String
    public let variant: FLiToVariant
    public let steps: Int
    public let seed: UInt64
    public let framing: FLiToFraming
    public let coordinateSystem: MeshCoordinateSystem
    public let format: FLiToSplatFormat
    public let input: MeshInputRecord
    public let occupiedCellCount: Int
    public let gaussianCount: Int
    public let sphericalHarmonicDegree: Int
    public let mesh: FLiToMeshInfo?
    public let checkpoints: [ModelArtifactPin]
    public let artifacts: [ModelArtifactPin]
}

public enum FLiToGenerator {
    public static func generate(
        imageURL: URL, outputDirectory: URL, checkpoint: FLiToCheckpoint,
        alreadyFramed: Bool = false, seed: UInt64 = 42, format: FLiToSplatFormat = .ply,
        mesh: Bool = false, progress: ((String) -> Void)? = nil
    ) throws -> FLiToRunManifest {
        try checkDestination(outputDirectory)
        let admitted = try VFXImageInputSnapshotBatch.capture([imageURL])
        defer { admitted.cleanup() }
        progress?("Preparing the object image")
        let source = try MediaImageIO.decodeOriented(admitted.snapshotURLs[0])
        try VFXImageInputValidator.validate(width: source.width, height: source.height, path: imageURL.path)
        let prepared = try FLiToPreprocessor.prepare(source, alreadyFramed: alreadyFramed)
        let archive = try PyTorchStateDictArchive(
            url: checkpoint.generatorURL, verifyEntryChecksums: false, lightning: true
        )
        defer { Memory.clearCache() }

        let context = try stage("Encoding RGB and alpha with DINOv2-L/14", progress) {
            let conditioner = try FLiToConditioner(
                dino: FLiToWeights(MLX.loadArrays(url: checkpoint.dinoURL)),
                patch: FLiToWeights(archive: archive, prefix: "patch_encoder.")
            )
            let size = FLiToPreprocessor.resolution
            let pixels = MLXArray(prepared.premultipliedRGBA, [1, size, size, 4])
            return try conditioner.encode(premultipliedRGBA: pixels)
        }

        let variant = checkpoint.variant
        let latent = try stage("Sampling \(variant.rawValue) with the EMA generator", progress) {
            let weights = try FLiToWeights(archive: archive, prefix: "velocity_estimator_ema.module.", dtype: .float16)
            return try FLiToSampler(variant: variant, weights: weights).sample(condition: context, seed: seed)
        }

        let voxels = try stage("Decoding LiTo structure tokens", progress) {
            let weights = try FLiToWeights(archive: archive, prefix: "pretrained_tokenizer.voxel_decoder.")
            return try FLiToDecoder(weights: weights).voxelLatents(latent)
        }
        let cells = try stage("Finding occupied cells in the 64³ volume", progress) {
            let decoder = try Trellis2StructureDecoder(checkpointURL: checkpoint.structureURL)
            return try FLiToDecoder.occupiedCells(logits: decoder.logits(latentTokens: voxels))
        }

        return try publish(
            to: outputDirectory, input: admitted.inputRecords[0], prepared: prepared,
            variant: variant, seed: seed, cellCount: cells.count, format: format
        ) { directory in
            var colors = FLiToMeshColors(capacity: mesh ? cells.count * FLiToGaussians.perCell : 0)
            try stage("Decoding Gaussian splats for \(cells.count) cells", progress) {
                let weights = try FLiToWeights(archive: archive, prefix: "pretrained_tokenizer.gs_decoder.")
                let decoder = FLiToDecoder(weights: weights)
                let features = try decoder.pointFeatures(latent, cells: cells)
                progress?("Writing \(cells.count * FLiToGaussians.perCell) Gaussian splats")
                try FLiToGaussians.write(to: directory, format: format, cells: cells, onBatch: { batch in
                    if mesh { colors.append(batch) }
                }) { range in
                    try decoder.gaussianParameters(features[range])
                }
            }
            guard mesh else { return nil }
            let surface = try stage("Decoding the LiTo mesh field", progress) {
                let weights = try FLiToWeights(archive: archive, prefix: "pretrained_tokenizer.mesh_decoder.")
                let field = try FLiToMeshDecoder(weights: weights).field(latent, cells: cells)
                return try FLiToSurface(field: field)
            }
            progress?("Extracting the surface and baking Gaussian colors")
            let object = try colors.bake(surface.mesh())
            try MeshGLBWriter.write(object, to: directory.appending(path: "object.glb"))
            return FLiToMeshInfo(
                resolution: surface.resolution, extraction: "marching-tetrahedra",
                vertexCount: object.vertexCount, triangleCount: object.triangleCount
            )
        }
    }

    // Materialize each stage's result before releasing its weights. In particular,
    // DINO, the EMA transformer and the two LiTo heads never need to coexist.
    private static func stage<T>(
        _ message: String, _ progress: ((String) -> Void)?, _ body: () throws -> T
    ) throws -> T {
        try Task.checkCancellation()
        progress?(message)
        let result = try body()
        Memory.clearCache()
        return result
    }

    public static func checkDestination(_ directory: URL) throws {
        guard !FileManager.default.fileExists(atPath: directory.path) else {
            throw FLiToError.invalidInput("Output directory already exists at \(directory.path).")
        }
    }

    static func publish(
        to output: URL, input: MeshInputRecord, prepared: FLiToInput,
        variant: FLiToVariant, seed: UInt64, cellCount: Int, format: FLiToSplatFormat,
        writeAssets: (URL) throws -> FLiToMeshInfo?
    ) throws -> FLiToRunManifest {
        try checkDestination(output)
        let manager = FileManager.default
        let parent = output.deletingLastPathComponent()
        try manager.createDirectory(at: parent, withIntermediateDirectories: true)
        let staging = parent.appending(path: ".flito-\(UUID().uuidString)")
        try manager.createDirectory(at: staging, withIntermediateDirectories: false)
        defer { try? manager.removeItem(at: staging) }
        let mesh = try writeAssets(staging)
        try MediaImageIO.writePNG(prepared.preview, to: staging.appending(path: "input.png"))
        let names = format.filenames + (mesh == nil ? [] : ["object.glb"]) + ["input.png"]
        let artifacts = try names.map { name in
            let file = staging.appending(path: name)
            return try ModelArtifactPin(
                filename: name, byteCount: ModelArtifactPin.fileByteCount(file), sha256: ModelArtifactPin.fileSHA256(file)
            )
        }
        let manifest = FLiToRunManifest(
            schemaVersion: 1, status: "completed", backend: "mere.run-native-mlx",
            modelID: variant.modelID, repository: FLiToResources.repository, revision: FLiToResources.revision,
            referenceRevision: FLiToResources.referenceRevision, variant: variant, steps: variant.steps,
            seed: seed, framing: prepared.framing, coordinateSystem: .modelXRightYUpZForward,
            format: format, input: input, occupiedCellCount: cellCount,
            gaussianCount: cellCount * FLiToGaussians.perCell, sphericalHarmonicDegree: 3,
            mesh: mesh, checkpoints: variant.artifacts, artifacts: artifacts
        )
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        try encoder.encode(manifest).write(to: staging.appending(path: "manifest.json"))
        try Task.checkCancellation()
        try manager.moveItem(at: staging, to: output)
        return manifest
    }
}
