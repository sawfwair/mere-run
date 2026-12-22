import Foundation
import MereRunCore
@preconcurrency import MLX

public struct InstantMeshMeshExtractionConfiguration: Equatable, Sendable {
    /// Number of cells per axis. The pinned checkpoint was trained at 128.
    public let gridResolution: Int
    public let includeVertexColors: Bool
    public let memory: InstantMeshMemoryConfiguration

    public init(
        gridResolution: Int = InstantMeshConfiguration.production.gridResolution,
        includeVertexColors: Bool = true,
        memory: InstantMeshMemoryConfiguration = .appleSilicon
    ) {
        self.gridResolution = gridResolution
        self.includeVertexColors = includeVertexColors
        self.memory = memory
    }
}

public enum InstantMeshIsosurfaceError: Error, Equatable, LocalizedError, Sendable {
    case invalidGridResolution(Int)
    case emptySurface(gridResolution: Int)
    case meshTooLarge

    public var errorDescription: String? {
        switch self {
        case .invalidGridResolution(let resolution):
            "InstantMesh extraction grid resolution must be between 2 and 256; received \(resolution)."
        case .emptySurface(let resolution):
            "InstantMesh SDF produced no isosurface on the \(resolution)-cell grid."
        case .meshTooLarge:
            "InstantMesh mesh exceeds the UInt32 indexed-mesh limit."
        }
    }
}

public struct InstantMeshMeshExtractionResult: Sendable {
    public let mesh: MeshAsset
    public let upstreamEmptyFieldRepairApplied: Bool

    public init(mesh: MeshAsset, upstreamEmptyFieldRepairApplied: Bool) {
        self.mesh = mesh
        self.upstreamEmptyFieldRepairApplied = upstreamEmptyFieldRepairApplied
    }
}

public enum InstantMeshIsosurfaceExtractor {
    /// Extracts the checkpoint SDF with a native marching-tetrahedra path.
    ///
    /// The learned SDF and deformation are exact. Tessellation intentionally
    /// does not port NVIDIA's per-file proprietary FlexiCubes implementation,
    /// so topology is not claimed to match the upstream extractor.
    public static func extractMesh(
        model: InstantMeshModel,
        sceneCode: InstantMeshSceneCode,
        sceneIndex: Int = 0,
        configuration: InstantMeshMeshExtractionConfiguration = InstantMeshMeshExtractionConfiguration()
    ) throws -> MeshAsset {
        try extractMeshWithMetadata(
            model: model,
            sceneCode: sceneCode,
            sceneIndex: sceneIndex,
            configuration: configuration
        ).mesh
    }

    public static func extractMeshWithMetadata(
        model: InstantMeshModel,
        sceneCode: InstantMeshSceneCode,
        sceneIndex: Int = 0,
        configuration: InstantMeshMeshExtractionConfiguration = InstantMeshMeshExtractionConfiguration()
    ) throws -> InstantMeshMeshExtractionResult {
        let cells = configuration.gridResolution
        guard (2...256).contains(cells) else {
            throw InstantMeshIsosurfaceError.invalidGridResolution(cells)
        }
        let pointsPerAxis = cells + 1
        let pointCount = pointsPerAxis * pointsPerAxis * pointsPerAxis
        let halfScale = model.configuration.gridScale / 2
        let denominator = Float(cells)
        var signedDistance = [Float](repeating: 0, count: pointCount)
        var deformedPositions = [Float](repeating: 0, count: pointCount * 3)

        for start in stride(from: 0, to: pointCount, by: configuration.memory.isosurfaceQueryChunkSize) {
            let end = min(start + configuration.memory.isosurfaceQueryChunkSize, pointCount)
            var positions: [Float] = []
            positions.reserveCapacity((end - start) * 3)
            for flatIndex in start..<end {
                let x = flatIndex / (pointsPerAxis * pointsPerAxis)
                let remainder = flatIndex % (pointsPerAxis * pointsPerAxis)
                let y = remainder / pointsPerAxis
                let z = remainder % pointsPerAxis
                positions.append((Float(x) / denominator * 2 - 1) * halfScale)
                positions.append((Float(y) / denominator * 2 - 1) * halfScale)
                positions.append((Float(z) / denominator * 2 - 1) * halfScale)
            }
            let positionArray = MLXArray(positions).reshaped(end - start, 3)
            let query = InstantMeshRenderer.query(
                model: model,
                sceneCode: sceneCode,
                sceneIndex: sceneIndex,
                positions: positionArray,
                chunkSize: configuration.memory.fieldQueryChunkSize
            )
            MLX.eval(query.signedDistance, query.deformation)
            let distances = query.signedDistance.reshaped(-1).asType(.float32).asArray(Float.self)
            let displacement = query.deformation.asType(.float32).asArray(Float.self)
            signedDistance.replaceSubrange(start..<end, with: distances)
            for local in 0..<(end - start) {
                let source = local * 3
                let destination = (start + local) * 3
                deformedPositions[destination] = positions[source] + displacement[source]
                deformedPositions[destination + 1] = positions[source + 1] + displacement[source + 1]
                deformedPositions[destination + 2] = positions[source + 2] + displacement[source + 2]
            }
        }
        // The pinned reconstruction graph intentionally repairs a completely
        // one-signed interior field before topology extraction. Reproduce the
        // upstream LRM behavior exactly: replace one center sample with the
        // positive sentinel and the outer two-sample shell with the negative
        // sentinel. For tiny diagnostic grids those sets can overlap, so the
        // upstream additive update semantics matter as well.
        let upstreamEmptyFieldRepairApplied = repairEmptyInteriorField(
            &signedDistance,
            pointsPerAxis: pointsPerAxis
        )
        var mesh = try polygonize(
            signedDistance: signedDistance,
            positions: deformedPositions,
            pointsPerAxis: pointsPerAxis
        )
        if configuration.includeVertexColors {
            let query = InstantMeshRenderer.query(
                model: model,
                sceneCode: sceneCode,
                sceneIndex: sceneIndex,
                positions: MLXArray(mesh.vertices).reshaped(mesh.vertexCount, 3),
                chunkSize: configuration.memory.fieldQueryChunkSize
            )
            MLX.eval(query.color)
            let rgb = query.color.asType(.float32).asArray(Float.self)
            var rgba = [UInt8](repeating: 255, count: mesh.vertexCount * 4)
            for vertex in 0..<mesh.vertexCount {
                rgba[vertex * 4] = byte(rgb[vertex * 3])
                rgba[vertex * 4 + 1] = byte(rgb[vertex * 3 + 1])
                rgba[vertex * 4 + 2] = byte(rgb[vertex * 3 + 2])
            }
            mesh = try MeshAsset(
                vertices: mesh.vertices,
                indices: mesh.indices,
                normals: mesh.normals,
                colorsRGBA8: rgba,
                coordinateSystem: mesh.coordinateSystem,
                units: mesh.units,
                inferredUnseenGeometry: mesh.inferredUnseenGeometry
            )
        }
        return InstantMeshMeshExtractionResult(
            mesh: mesh,
            upstreamEmptyFieldRepairApplied: upstreamEmptyFieldRepairApplied
        )
    }

    private static func flat(_ x: Int, _ y: Int, _ z: Int, pointsPerAxis: Int) -> Int {
        x * pointsPerAxis * pointsPerAxis + y * pointsPerAxis + z
    }

    private static func byte(_ value: Float) -> UInt8 {
        UInt8(clamping: Int((min(1, max(0, value)) * 255).rounded()))
    }

    @discardableResult
    static func repairEmptyInteriorField(
        _ signedDistance: inout [Float],
        pointsPerAxis: Int
    ) -> Bool {
        precondition(pointsPerAxis >= 3)
        precondition(signedDistance.count == pointsPerAxis * pointsPerAxis * pointsPerAxis)
        var hasPositiveInterior = false
        var hasNegativeInterior = false
        for x in 1..<(pointsPerAxis - 1) {
            for y in 1..<(pointsPerAxis - 1) {
                for z in 1..<(pointsPerAxis - 1) {
                    let value = signedDistance[flat(x, y, z, pointsPerAxis: pointsPerAxis)]
                    hasPositiveInterior = hasPositiveInterior || value > 0
                    hasNegativeInterior = hasNegativeInterior || value < 0
                }
            }
        }
        guard !hasPositiveInterior || !hasNegativeInterior else { return false }

        let minimum = signedDistance.min() ?? 0
        let maximum = signedDistance.max() ?? 0
        let positiveUpdate = 1 - minimum
        let negativeUpdate = -1 - maximum
        let cells = pointsPerAxis - 1
        let centerCoordinate = cells / 2 + 1
        let centerIndex = flat(
            centerCoordinate,
            centerCoordinate,
            centerCoordinate,
            pointsPerAxis: pointsPerAxis
        )

        var replacements: [Int: Float] = [centerIndex: positiveUpdate]
        for x in 0..<pointsPerAxis {
            for y in 0..<pointsPerAxis {
                for z in 0..<pointsPerAxis where
                    x < 2 || x >= pointsPerAxis - 2
                        || y < 2 || y >= pointsPerAxis - 2
                        || z < 2 || z >= pointsPerAxis - 2 {
                    let index = flat(x, y, z, pointsPerAxis: pointsPerAxis)
                    replacements[index, default: 0] += negativeUpdate
                }
            }
        }
        for (index, value) in replacements where value != 0 {
            signedDistance[index] = value
        }
        return true
    }

    static func polygonize(
        signedDistance: [Float],
        positions: [Float],
        pointsPerAxis: Int
    ) throws -> MeshAsset {
        precondition(signedDistance.count == pointsPerAxis * pointsPerAxis * pointsPerAxis)
        precondition(positions.count == signedDistance.count * 3)
        do {
            return try MarchingTetrahedra.extract(
                pointsPerAxis: pointsPerAxis,
                value: { signedDistance[$0] },
                position: { index in
                    let i = index * 3
                    return SIMD3(positions[i], positions[i + 1], positions[i + 2])
                }
            )
        } catch MarchingTetrahedra.Failure.emptySurface {
            throw InstantMeshIsosurfaceError.emptySurface(gridResolution: pointsPerAxis - 1)
        } catch MarchingTetrahedra.Failure.meshTooLarge {
            throw InstantMeshIsosurfaceError.meshTooLarge
        }
    }
}
