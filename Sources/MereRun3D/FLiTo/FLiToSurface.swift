import Foundation
@preconcurrency import MLX

/// The SDF is predicted per corner. Average coincident predictions *before*
/// applying tanh to the deformation. Unobserved grid vertices lie outside,
/// including the one-cell halo needed to close the sparse field.
struct FLiToSurface {
    let resolution: Int
    private let pointsPerAxis: Int
    private let slots: [Int32]
    private let values: [SIMD4<Float>]
    let activeCells: [Int]

    init(field: Trellis2SparseTensor, resolution: Int = 256) throws {
        self.resolution = resolution
        // R cells have R+1 vertices. One exterior layer at either end
        // closes the field even if an inside sample touches a grid face.
        let n = resolution + 3
        pointsPerAxis = n
        let plane = n * n
        let parameters = field.features.asArray(Float.self)
        guard field.channels == 32, parameters.allSatisfy(\.isFinite) else {
            throw FLiToError.invalidOutput("The mesh head must predict eight finite distances and displacements per cell.")
        }
        var slots = [Int32](repeating: -1, count: n * plane)
        var values = [SIMD4<Float>]()
        var counts = [UInt8]()
        var indices = [Int]()
        let corners = [0, plane, n, plane + n, 1, plane + 1, n + 1, plane + n + 1]
        for (row, cell) in field.coordinates.enumerated() {
            if row.isMultiple(of: 8_192) { try Task.checkCancellation() }
            let origin = ((Int(cell.x) + 1) * n + Int(cell.y) + 1) * n + Int(cell.z) + 1
            for corner in 0..<8 {
                let key = origin + corners[corner]
                if slots[key] == -1 {
                    slots[key] = Int32(values.count)
                    values.append(.zero)
                    indices.append(key)
                    counts.append(0)
                }
                let slot = Int(slots[key])
                let i = 32 * row + 8 + corner * 3
                values[slot] += SIMD4(parameters[i], parameters[i + 1], parameters[i + 2], parameters[32 * row + corner])
                counts[slot] += 1
            }
        }

        var seen = [Bool](repeating: false, count: slots.count)
        var active = [Int]()
        let scale = 1 / Float(resolution)
        for (slot, index) in indices.enumerated() {
            if slot.isMultiple(of: 8_192) { try Task.checkCancellation() }
            let sample = values[slot] / Float(counts[slot])
            // LiTo's bias is -1/R, with negative SDF inside. The shared
            // marching tetrahedra extractor takes positive values inside.
            let distance = scale - sample.w
            values[slot] = SIMD4(tanh(sample.x) * scale, tanh(sample.y) * scale, tanh(sample.z) * scale, distance)
            if distance < 0 { continue }
            for offset in corners {
                let origin = index - offset
                if !seen[origin] {
                    seen[origin] = true
                    active.append(origin)
                }
            }
        }
        self.slots = slots
        self.values = values
        activeCells = active
    }

    func distance(at index: Int) -> Float {
        let slot = Int(slots[index])
        return slot < 0 ? -1 : values[slot].w
    }

    func position(at index: Int) -> SIMD3<Float> {
        let n = pointsPerAxis
        let xyz = SIMD3(Float(index / (n * n)), Float(index / n % n), Float(index % n)) - 1
        let point = xyz * (2 / Float(resolution)) - 1
        let slot = Int(slots[index])
        if slot < 0 { return point }
        let delta = values[slot]
        return point + SIMD3(delta.x, delta.y, delta.z)
    }

    func mesh() throws -> MeshAsset {
        do {
            return try MarchingTetrahedra.extract(
                pointsPerAxis: pointsPerAxis, activeCells: activeCells, value: distance,
                position: { FLiToExportFrame.position(position(at: $0)) }
            )
        } catch MarchingTetrahedra.Failure.emptySurface {
            throw FLiToError.invalidOutput("The predicted signed distances contain no surface.")
        } catch MarchingTetrahedra.Failure.meshTooLarge {
            throw FLiToError.invalidOutput("The extracted mesh exceeds the 32-bit index limit.")
        }
    }
}
