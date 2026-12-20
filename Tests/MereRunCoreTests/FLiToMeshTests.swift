import Foundation
@testable import MereRun3D
import MLX
import XCTest

final class FLiToMeshTests: MereRunCoreTestCase {
    func testRoundedIntersectionsLeaveNoZeroAreaTrianglesOrOrphanVertices() throws {
        // The first cell's small positive corner rounds to a single point
        // at Float precision. The second contains a valid planar slice.
        let mesh = try MarchingTetrahedra.extract(
            pointsPerAxis: 3, activeCells: [0, 9],
            value: { $0 == 0 ? 1e-11 : ($0 / 9 == 2 ? 1 : -1) },
            position: { SIMD3(Float($0 / 9), Float($0 / 3 % 3), Float($0 % 3)) + 1 }
        )
        XCTAssertEqual(mesh.triangleCount, 8)
        XCTAssertEqual(mesh.vertexCount, 9)
        XCTAssertEqual(Set(mesh.indices), Set(0..<UInt32(mesh.vertexCount)))
        let normals = try XCTUnwrap(mesh.normals)
        for i in stride(from: 0, to: mesh.vertices.count, by: 3) {
            XCTAssertEqual(mesh.vertices[i], 2.5)
            XCTAssertEqual(Array(normals[i..<(i + 3)]), [-1, 0, 0])
        }
    }

    func testStreamingSparseKernelRowsKeepsTheSamePartialSums() throws {
        let coordinates = (Int32(0)..<27).map { i in
            Trellis2VoxelCoordinate(x: i / 9, y: i / 3 % 3, z: i % 3)
        }
        let features = MLXArray((0..<54).map(Float.init), [27, 2])
        let grid = try Trellis2SparseTensor(features: features, coordinates: coordinates)
        let kernel = MLXArray((0..<108).map { Float($0 - 54) }, [2, 3, 3, 3, 2])
        let bias = MLXArray([Float(1), -2])
        let expected = try Trellis2SparseOperations.convolution(grid, kernel: kernel, bias: bias)
        let actual = try Trellis2SparseOperations.convolution(grid, kernel: kernel, bias: bias, streamKernelRows: true)
        XCTAssertEqual(actual.features.asArray(Float.self), expected.features.asArray(Float.self))
    }

    func testExactlyZeroFaceWeldsVerticesAndSkipsZeroAreaContacts() throws {
        let mesh = try MarchingTetrahedra.extract(
            pointsPerAxis: 3, activeCells: [9, 10, 12, 13],
            value: { 1 - Float($0 / 9) },
            position: { SIMD3(Float($0 / 9), Float($0 / 3 % 3), Float($0 % 3)) }
        )
        XCTAssertEqual(mesh.vertexCount, 9)
        XCTAssertEqual(mesh.triangleCount, 8)
        let normals = try XCTUnwrap(mesh.normals)
        for i in stride(from: 0, to: mesh.vertices.count, by: 3) {
            XCTAssertEqual(mesh.vertices[i], 1)
            XCTAssertEqual(Array(normals[i..<(i + 3)]), [1, 0, 0])
        }
    }

    func testSharedCornerAveragesDistancesAndDeformationsBeforeActivation() throws {
        var first = [Float](repeating: 0, count: 32)
        var second = first
        // Corner 1 of (1,1,1) is corner 0 of (2,1,1).
        first[1] = -0.75
        first[8 + 3] = 2
        second[0] = 0.25
        let features = MLXArray(first + second, [2, 32])
        let grid = try Trellis2SparseTensor(features: features, coordinates: [
            .init(x: 1, y: 1, z: 1), .init(x: 2, y: 1, z: 1)
        ])
        let surface = try FLiToSurface(field: grid, resolution: 4)
        // Grid vertices include a one-sample exterior layer on either side.
        let corner = (3 * 7 + 2) * 7 + 2
        XCTAssertEqual(surface.distance(at: corner), 0.5)
        XCTAssertEqual(surface.position(at: corner).x, tanh(Float(1)) / 4, accuracy: 1e-6)
        XCTAssertEqual(surface.position(at: corner).y, -0.5)
        XCTAssertEqual(surface.position(at: corner).z, -0.5)
        XCTAssertEqual(surface.distance(at: 0), -1)
        XCTAssertEqual(surface.position(at: 0), [-1.5, -1.5, -1.5])
    }

    func testBoundaryCellsRemainClosedAtBothCornersOfTheVolume() throws {
        let row = [Float](repeating: 0, count: 32)
        let grid = try Trellis2SparseTensor(
            features: MLXArray(row + row, [2, 32]),
            coordinates: [.init(x: 0, y: 0, z: 0), .init(x: 3, y: 3, z: 3)]
        )
        let mesh = try FLiToSurface(field: grid, resolution: 4).mesh()
        XCTAssertLessThan(mesh.bounds.minimum[0], -1)
        XCTAssertGreaterThan(mesh.bounds.maximum[0], 1)
        assertClosed(mesh)
    }

    private func assertClosed(_ mesh: MeshAsset) {
        var edges = Set<SIMD2<UInt32>>()
        for i in stride(from: 0, to: mesh.indices.count, by: 3) {
            for j in 0..<3 {
                let a = mesh.indices[i + j]
                let b = mesh.indices[i + ((j + 1) % 3)]
                XCTAssertTrue(edges.insert(SIMD2(a, b)).inserted)
            }
        }
        for edge in edges { XCTAssertTrue(edges.contains([edge.y, edge.x])) }
    }

    func testSparseHaloClosesAroundOneInsideVertexWithOutwardWinding() throws {
        var row = [Float](repeating: 1, count: 8) + [Float](repeating: 0, count: 24)
        func field() throws -> FLiToSurface {
            let grid = try Trellis2SparseTensor(
                features: MLXArray(row, [1, 32]), coordinates: [.init(x: 2, y: 2, z: 2)]
            )
            return try FLiToSurface(field: grid, resolution: 4)
        }
        XCTAssertThrowsError(try field().mesh())
        row[0] = -1
        let surface = try field()
        XCTAssertEqual(surface.activeCells.count, 8)
        let mesh = try surface.mesh()
        let normals = try XCTUnwrap(mesh.normals)
        XCTAssertEqual(mesh.vertexCount, 14)
        XCTAssertEqual(mesh.triangleCount, 24)
        assertClosed(mesh)
        for i in stride(from: 0, to: normals.count, by: 3) {
            let point = SIMD3(mesh.vertices[i], mesh.vertices[i + 1], mesh.vertices[i + 2])
            let normal = SIMD3(normals[i], normals[i + 1], normals[i + 2])
            XCTAssertGreaterThan((point * normal).sum(), 0)
            XCTAssertEqual((normal * normal).sum(), 1, accuracy: 1e-5)
        }
        row[0] = .nan
        XCTAssertThrowsError(try field())
    }

    func testMeshAttentionUsesTheUnpaddedScaleForEachHead() {
        let query = MLXArray((0..<(7 * 64)).map { sin(Float($0) * 0.032) }, [7, 64])
        let key = MLXArray((0..<(19 * 64)).map { cos(Float($0) * 0.017) }, [19, 64])
        let value = sin(key * 3)
        let expected = (0..<2).map { head in
            let range = (32 * head)..<(32 * (head + 1))
            let scores = MLX.matmul(query[0..., range], key[0..., range].T) / sqrt(Float(32))
            return MLX.matmul(softmax(scores, axis: -1), value[0..., range])
        }
        let actual = FLiToWeights.sdpa(query, key, value, heads: 2)
        XCTAssertEqual(actual.shape, [7, 64])
        XCTAssertLessThan(MLX.max(abs(actual - MLX.concatenated(expected, axis: -1))).item(Float.self), 1e-5)
    }

    func testSubdivisionPreservesKRSCShortcutOrderAndRepeatsParents() throws {
        let prefix = "upsample.0"
        var kernel = [Float](repeating: 0, count: 32 * 64)
        kernel[1 * 32 + 7] = -2
        kernel[60 * 32 + 8] = 3
        let weights = FLiToWeights([
            "\(prefix).act_layers.0.weight": .ones([64]),
            "\(prefix).act_layers.0.bias": .zeros([64]),
            "\(prefix).out_layers.0.conv.weight": .zeros([32, 3, 3, 3, 64]),
            "\(prefix).out_layers.0.conv.bias": .zeros([32]),
            "\(prefix).out_layers.1.weight": .ones([32]),
            "\(prefix).out_layers.1.bias": .zeros([32]),
            "\(prefix).out_layers.3.conv.weight": .zeros([32, 3, 3, 3, 32]),
            "\(prefix).out_layers.3.conv.bias": .ones([32]),
            "\(prefix).skip_connection.conv.weight": MLXArray(kernel, [32, 1, 1, 1, 64]),
            "\(prefix).skip_connection.conv.bias": .ones([32])
        ])
        let grid = try Trellis2SparseTensor(
            features: MLXArray((0..<128).map(Float.init), [2, 64]),
            coordinates: [.init(x: 3, y: 5, z: 7), .init(x: 4, y: 5, z: 7)]
        )
        let result = try FLiToMeshDecoder(weights: weights).subdivide(grid, index: 0, channels: 32)
        XCTAssertEqual(result.features.shape, [16, 32])
        XCTAssertEqual(result.coordinates[0], .init(x: 6, y: 10, z: 14))
        XCTAssertEqual(result.coordinates[1], .init(x: 6, y: 10, z: 15))
        XCTAssertEqual(result.coordinates[4], .init(x: 7, y: 10, z: 14))
        XCTAssertEqual(result.coordinates[15], .init(x: 9, y: 11, z: 15))
        let rows = result.features.asArray(Float.self)
        for i in 0..<16 {
            XCTAssertEqual(rows[i * 32], 2)
            XCTAssertEqual(rows[i * 32 + 7], i < 8 ? 0 : -128)
            XCTAssertEqual(rows[i * 32 + 8], i < 8 ? 182 : 374)
        }
    }

    func testMeshMapsModelYRightZUpXForwardToExportXYZ() throws {
        var row = [Float](repeating: 1.25, count: 8) + [Float](repeating: 0, count: 24)
        row[0] = -0.75
        let grid = try Trellis2SparseTensor(
            features: MLXArray(row, [1, 32]), coordinates: [.init(x: 1, y: 2, z: 3)]
        )
        let mesh = try FLiToSurface(field: grid, resolution: 4).mesh()
        XCTAssertEqual(mesh.bounds.minimum, [-0.25, 0.25, -0.75])
        XCTAssertEqual(mesh.bounds.maximum, [0.25, 0.75, -0.25])
    }

    func testCoincidentGaussiansAcrossBatchesSelectTheClosestColor() throws {
        var baker = FLiToMeshColors()
        for x in [63, 0, 32] {
            var shape = [Float](repeating: 0, count: 64 * 10)
            var color = [Float](repeating: 0, count: 64 * 49)
            for i in 0..<64 {
                shape[10 * i + 3] = 1
                color[49 * i + 1] = x == 0 ? -2 : (x == 63 ? 2 : 0)
            }
            baker.append(try FLiToGaussians(
                cells: [FLiToCell(x: x, y: 32, z: 32)],
                shape: MLXArray(shape, [64, 10]), color: MLXArray(color, [64, 49])
            ))
        }
        let mesh = try MeshAsset(
            vertices: [0, 0, -1, 0, 0.1, 0, 0, 0, 1], indices: [0, 1, 2], inferredUnseenGeometry: true
        )
        let colors = try XCTUnwrap(baker.bake(mesh).colorsRGBA8)
        XCTAssertEqual([colors[0], colors[4], colors[8]], [0, 128, 255])
    }

    func testBakedVertexColorsMatchEightNearestGaussianReference() throws {
        let cell = FLiToCell(x: 32, y: 32, z: 32)
        var shape = [Float](repeating: 0, count: 64 * 10)
        var color = [Float](repeating: 0, count: 64 * 49)
        for i in 0..<64 {
            shape[10 * i] = sin(Float(i)) * 1.2
            shape[10 * i + 1] = cos(Float(i) * 0.725)
            shape[10 * i + 2] = Float(i) / 32 - 1
            shape[10 * i + 3] = 1
            color[49 * i] = Float(i) / 12 - 3
            color[49 * i + 1] = Float(i) / 15 - 2
            color[49 * i + 2] = -1
            color[49 * i + 3] = 1
        }
        let batch = try FLiToGaussians(
            cells: [cell], shape: MLXArray(shape, [64, 10]), color: MLXArray(color, [64, 49])
        )
        var baker = FLiToMeshColors()
        baker.append(batch)
        let mesh = try MeshAsset(
            vertices: [0, 0, 0, 0.03, 0, 0.02, 0.005, 0.027, 0.04],
            indices: [0, 1, 2], inferredUnseenGeometry: true
        )
        let baked = try baker.bake(mesh)
        let colors = try XCTUnwrap(baked.colorsRGBA8)
        // 32,769 vertices spans both parallel chunks and a one-row tail batch.
        let repeated = try MeshAsset(
            vertices: Array(Array(repeating: mesh.vertices, count: 10_923).joined()),
            indices: mesh.indices, inferredUnseenGeometry: true
        )
        let parallel = try XCTUnwrap(baker.bake(repeated).colorsRGBA8)
        XCTAssertTrue(parallel.elementsEqual(Array(repeating: colors, count: 10_923).joined()))
        let xyz = batch.xyz.asArray(Float.self)
        for vertex in 0..<3 {
            var neighbors = [(index: Int, distance: Float)]()
            for i in 0..<64 {
                var squared: Float = 0
                for j in 0..<3 {
                    let delta = xyz[3 * i + j] - mesh.vertices[3 * vertex + j]
                    squared += delta * delta
                }
                neighbors.append((i, sqrt(squared)))
            }
            let nearest = neighbors.sorted { $0.distance < $1.distance }.prefix(8)
            var total: Float = 0
            var red: Float = 0
            for (i, distance) in nearest {
                let opacity = 1 / (1 + exp(-color[49 * i] - 0.1))
                let weight = opacity / (0.001 + distance)
                red += weight * min(1, max(0, 0.5 + color[49 * i + 1] * 0.2820948))
                total += weight
            }
            XCTAssertEqual(colors[vertex * 4], UInt8((255 * red / total).rounded()))
            XCTAssertEqual(Array(colors[(vertex * 4 + 1)..<(vertex * 4 + 4)]), [56, 199, 255])
        }
    }
}
