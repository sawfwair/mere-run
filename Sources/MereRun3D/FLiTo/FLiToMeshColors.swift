import Foundation
@preconcurrency import MLX

/// Bake the eight closest Gaussian DC colors onto each vertex. An implicit
/// k-d tree keeps the query local without materializing a vertex × splat matrix.
struct FLiToMeshColors {
    struct Sample {
        let position: SIMD3<Float>
        let rgb: SIMD3<Float>
        let opacity: Float
    }

    private var samples: [Sample] = []

    init(capacity: Int = 0) {
        samples.reserveCapacity(capacity)
    }

    mutating func append(_ batch: FLiToGaussians) {
        let centers = batch.xyz.asArray(Float.self)
        let dc = batch.coefficients[0..., 0]
        let color = clip(dc * 0.28209479177387814 + 0.5, min: 0, max: 1).asArray(Float.self)
        let opacity = sigmoid(batch.opacityLogit).asArray(Float.self)
        for i in opacity.indices {
            let start = i * 3
            samples.append(Sample(
                position: SIMD3(centers[start], centers[start + 1], centers[start + 2]),
                rgb: SIMD3(color[start], color[start + 1], color[start + 2]),
                opacity: opacity[i]
            ))
        }
    }

    mutating func bake(_ mesh: MeshAsset) throws -> MeshAsset {
        try partition(samples.indices, axis: 0)
        // Queries share an immutable tree and write disjoint RGBA rows.
        // Bound each batch so cancellation is checked on the calling task.
        let tree = self
        let batch = 32_768
        var colors = [UInt8](repeating: 255, count: mesh.vertexCount * 4)
        try colors.withUnsafeMutableBufferPointer { output in
            for start in stride(from: 0, to: mesh.vertexCount, by: batch) {
                try Task.checkCancellation()
                Trellis2Parallel.chunks(min(batch, mesh.vertexCount - start), chunk: 512) { range in
                    for row in range {
                        let i = start + row
                        let p = i * 3
                        let rgb = tree.color(at: SIMD3(mesh.vertices[p], mesh.vertices[p + 1], mesh.vertices[p + 2]))
                        for c in 0..<3 {
                            output[4 * i + c] = UInt8(clamping: Int((255 * rgb[c]).rounded()))
                        }
                    }
                }
            }
        }
        return try MeshAsset(
            vertices: mesh.vertices, indices: mesh.indices, normals: mesh.normals, colorsRGBA8: colors,
            coordinateSystem: mesh.coordinateSystem, units: mesh.units, inferredUnseenGeometry: true
        )
    }

    private func color(at point: SIMD3<Float>) -> SIMD3<Float> {
        var nearest = Nearest()
        search(point, in: samples.indices, axis: 0, nearest: &nearest)
        var rgb = SIMD3<Float>.zero
        var total: Float = 0
        for j in 0..<8 where nearest.indices[j] >= 0 {
            let splat = samples[Int(nearest.indices[j])]
            let weight = splat.opacity / (sqrt(nearest.distances[j]) + 0.001)
            rgb += splat.rgb * weight
            total += weight
        }
        return rgb / max(total, 1e-8)
    }

    private struct Nearest {
        var indices = SIMD8<Int32>(repeating: -1)
        var distances = SIMD8<Float>(repeating: .infinity)

        mutating func insert(_ point: Int, distance: Float) {
            guard distance < distances[7] else { return }
            var i = 7
            while i > 0 && distance < distances[i - 1] {
                distances[i] = distances[i - 1]
                indices[i] = indices[i - 1]
                i -= 1
            }
            distances[i] = distance
            indices[i] = Int32(point)
        }
    }

    private mutating func partition(_ range: Range<Int>, axis: Int) throws {
        if range.count <= 16 { return }
        try Task.checkCancellation()
        let middle = range.lowerBound + range.count / 2
        select(middle, in: range, axis: axis)
        try partition(range.lowerBound..<middle, axis: (axis + 1) % 3)
        try partition((middle + 1)..<range.upperBound, axis: (axis + 1) % 3)
    }

    // Only the median needs to be in order at each split. Three-way
    // partitioning handles the repeated coordinates of coincident splats.
    private mutating func select(_ target: Int, in range: Range<Int>, axis: Int) {
        var start = range.lowerBound
        var end = range.upperBound
        while end - start > 1 {
            let a = samples[start].position[axis]
            let b = samples[(start + end) / 2].position[axis]
            let c = samples[end - 1].position[axis]
            let pivot = max(min(a, b), min(max(a, b), c))
            var less = start, greater = end, i = start
            while i < greater {
                let value = samples[i].position[axis]
                if value < pivot {
                    samples.swapAt(less, i)
                    less += 1
                    i += 1
                } else if value > pivot {
                    greater -= 1
                    samples.swapAt(i, greater)
                } else {
                    i += 1
                }
            }
            if target < less {
                end = less
            } else if target >= greater {
                start = greater
            } else {
                return
            }
        }
    }

    private func search(
        _ point: SIMD3<Float>, in range: Range<Int>, axis: Int, nearest: inout Nearest
    ) {
        if range.count <= 16 {
            for index in range {
                let d = samples[index].position - point
                nearest.insert(index, distance: (d * d).sum())
            }
            return
        }
        let middle = range.lowerBound + range.count / 2
        let delta = samples[middle].position - point
        nearest.insert(middle, distance: (delta * delta).sum())
        let left = range.lowerBound..<middle
        let right = (middle + 1)..<range.upperBound
        let leftFirst = delta[axis] >= 0
        let next = (axis + 1) % 3
        search(point, in: leftFirst ? left : right, axis: next, nearest: &nearest)
        if delta[axis] * delta[axis] < nearest.distances[7] {
            search(point, in: leftFirst ? right : left, axis: next, nearest: &nearest)
        }
    }
}
