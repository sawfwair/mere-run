import Foundation

/// Shared indexed isosurface extraction. Grid vertices are indexed with Z
/// varying fastest, and nonnegative values are inside. A sparse caller can
/// supply just the lower-corner indices of cubes that may cross the surface.
enum MarchingTetrahedra {
    enum Failure: Error {
        case emptySurface
        case meshTooLarge
    }

    private struct EdgeKey: Hashable {
        let lower: Int
        let upper: Int

        init(_ a: Int, _ b: Int) {
            lower = min(a, b)
            upper = max(a, b)
        }
    }

    static func extract(
        pointsPerAxis n: Int, activeCells: [Int]? = nil,
        value: (Int) -> Float, position: (Int) -> SIMD3<Float>
    ) throws -> MeshAsset {
        let plane = n * n
        let cornerOffsets = [0, plane, plane + n, n, 1, plane + 1, plane + n + 1, n + 1]
        let tetrahedra = [
            [0, 5, 1, 6], [0, 1, 2, 6], [0, 2, 3, 6],
            [0, 3, 7, 6], [0, 7, 4, 6], [0, 4, 5, 6],
        ]
        var vertices: [Float] = []
        var indices: [UInt32] = []
        var vertexByEdge: [EdgeKey: UInt32] = [:]
        var droppedFace = false

        func vertex(pointA: Int, pointB: Int, valueA: Float, valueB: Float) throws -> UInt32 {
            // All incident edges meet at the same vertex when a sample is
            // exactly on the surface. Share it even across tetrahedra.
            var key: EdgeKey
            if valueA == 0 {
                key = EdgeKey(pointA, pointA)
            } else if valueB == 0 {
                key = EdgeKey(pointB, pointB)
            } else {
                key = EdgeKey(pointA, pointB)
            }
            if let existing = vertexByEdge[key] { return existing }
            guard vertices.count / 3 < Int(UInt32.max) else {
                throw Failure.meshTooLarge
            }
            let point: SIMD3<Float>
            if key.lower == key.upper {
                point = position(key.lower)
            } else {
                let a = position(pointA)
                let b = position(pointB)
                point = a + (b - a) * (valueA / (valueA - valueB))
                // A nonzero distance can still round to the grid vertex in
                // Float. Weld it just like a sample exactly on the surface.
                if point == a || point == b {
                    let corner = point == a ? pointA : pointB
                    key = EdgeKey(corner, corner)
                    if let existing = vertexByEdge[key] { return existing }
                }
            }
            let index = UInt32(vertices.count / 3)
            vertices.append(contentsOf: [point.x, point.y, point.z])
            vertexByEdge[key] = index
            return index
        }

        func outputPosition(_ index: UInt32) -> SIMD3<Float> {
            let offset = Int(index) * 3
            return SIMD3<Float>(vertices[offset], vertices[offset + 1], vertices[offset + 2])
        }

        func dot(_ a: SIMD3<Float>, _ b: SIMD3<Float>) -> Float { a.x * b.x + a.y * b.y + a.z * b.z }
        func cross(_ a: SIMD3<Float>, _ b: SIMD3<Float>) -> SIMD3<Float> {
            SIMD3<Float>(
                a.y * b.z - a.z * b.y,
                a.z * b.x - a.x * b.z,
                a.x * b.y - a.y * b.x
            )
        }

        func appendTriangle(_ a: UInt32, _ b: UInt32, _ c: UInt32, outward: SIMD3<Float>) {
            let pa = outputPosition(a)
            let pb = outputPosition(b)
            let pc = outputPosition(c)
            let normal = cross(pb - pa, pc - pa)
            guard normal != .zero else {
                droppedFace = true
                return
            }
            if dot(normal, outward) >= 0 {
                indices.append(contentsOf: [a, b, c])
            } else {
                indices.append(contentsOf: [a, c, b])
            }
        }

        func process(_ origin: Int) throws {
            let points = cornerOffsets.map { origin + $0 }
            let values = points.map(value)
            let insideCount = values.reduce(0) { $0 + ($1 >= 0 ? 1 : 0) }
            if insideCount == 0 || insideCount == 8 { return }
            for tetrahedron in tetrahedra {
                let inside = tetrahedron.filter { values[$0] >= 0 }
                let outside = tetrahedron.filter { values[$0] < 0 }
                if inside.isEmpty || outside.isEmpty { continue }
                // A zero-valued point or edge touching the tetrahedron alone
                // has no area. A zero-valued face still needs outward winding.
                if inside.count < 3 && inside.allSatisfy({ values[$0] == 0 }) { continue }
                let outward = position(points[outside[0]]) - position(points[inside[0]])
                if inside.count == 1 || inside.count == 3 {
                    let loneInside = inside.count == 1
                    let lone = loneInside ? inside[0] : outside[0]
                    let others = loneInside ? outside : inside
                    let intersections = try others.map {
                        try vertex(
                            pointA: points[lone], pointB: points[$0],
                            valueA: values[lone], valueB: values[$0]
                        )
                    }
                    appendTriangle(intersections[0], intersections[1], intersections[2], outward: outward)
                } else {
                    let a = inside[0]
                    let b = inside[1]
                    let c = outside[0]
                    let d = outside[1]
                    let ac = try vertex(pointA: points[a], pointB: points[c], valueA: values[a], valueB: values[c])
                    let ad = try vertex(pointA: points[a], pointB: points[d], valueA: values[a], valueB: values[d])
                    let bc = try vertex(pointA: points[b], pointB: points[c], valueA: values[b], valueB: values[c])
                    let bd = try vertex(pointA: points[b], pointB: points[d], valueA: values[b], valueB: values[d])
                    appendTriangle(ac, bc, ad, outward: outward)
                    appendTriangle(ad, bc, bd, outward: outward)
                }
            }
        }
        if let activeCells {
            for (i, index) in activeCells.enumerated() {
                if i.isMultiple(of: 4_096) { try Task.checkCancellation() }
                try process(index)
            }
        } else {
            for x in 0..<(n - 1) {
                try Task.checkCancellation()
                for y in 0..<(n - 1) {
                    for z in 0..<(n - 1) { try process((x * n + y) * n + z) }
                }
            }
        }
        guard !vertices.isEmpty, !indices.isEmpty else {
            throw Failure.emptySurface
        }
        if droppedFace {
            compact(vertices: &vertices, indices: &indices)
        }
        return try MeshAsset(
            vertices: vertices,
            indices: indices,
            normals: MeshNormals.generate(vertices: vertices, indices: indices),
            coordinateSystem: .modelXRightYUpZForward,
            units: .normalizedObjectSpace,
            inferredUnseenGeometry: true
        )
    }

    // Vertices used only by collapsed faces have no normal. Keep vertex
    // order for every surviving face and avoid moving the whole mesh.
    private static func compact(vertices: inout [Float], indices: inout [UInt32]) {
        var remap = [UInt32](repeating: .max, count: vertices.count / 3)
        for index in indices { remap[Int(index)] = 0 }
        var count = 0
        for i in remap.indices where remap[i] != .max {
            remap[i] = UInt32(count)
            if i != count {
                for axis in 0..<3 { vertices[count * 3 + axis] = vertices[i * 3 + axis] }
            }
            count += 1
        }
        if count == remap.count { return }
        vertices.removeLast(vertices.count - count * 3)
        for i in indices.indices { indices[i] = remap[Int(indices[i])] }
    }
}
