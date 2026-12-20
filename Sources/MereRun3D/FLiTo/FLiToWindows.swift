import Foundation
@preconcurrency import MLX

/// A cell in the 64³ occupancy grid, in object coordinates (X, Y, Z).
struct FLiToCell: Equatable {
    let x: Int
    let y: Int
    let z: Int

    var center: [Float] {
        [x, y, z].map { (Float($0) + 0.5) / 32 - 1 }
    }
}

/// The two local self-attention layers alternate 0.25-wide windows offset
/// by half a window. Compute memberships once and reuse them in all six
/// Gaussian blocks. Bucket similar lengths to limit padding on thin objects.
struct FLiToWindows {
    private struct Bucket {
        let indices: MLXArray
        let validKeys: MLXArray
        let count: Int
    }

    private let buckets: [Bucket]
    private let inverse: MLXArray

    init(cells: [FLiToCell], shifted: Bool) {
        let offset = shifted ? 4 : 0
        var groups = [[Int32]](repeating: [], count: 9 * 9 * 9)
        for (index, cell) in cells.enumerated() {
            let i = (cell.x + offset) / 8
            let j = (cell.y + offset) / 8
            let k = (cell.z + offset) / 8
            groups[(k * 9 + j) * 9 + i].append(Int32(index))
        }

        var buckets = [Bucket]()
        var inverse = [Int32](repeating: 0, count: cells.count)
        var start = 0
        for length in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512] {
            let windows = groups.filter { $0.count > length / 2 && $0.count <= length }
            if windows.isEmpty { continue }
            var indices = [Int32](repeating: 0, count: windows.count * length)
            var valid = [Bool](repeating: false, count: indices.count)
            for (window, rows) in windows.enumerated() {
                for (column, row) in rows.enumerated() {
                    let position = window * length + column
                    indices[position] = row
                    valid[position] = true
                    inverse[Int(row)] = Int32(start + position)
                }
            }
            buckets.append(Bucket(
                indices: MLXArray(indices),
                validKeys: MLXArray(valid, [windows.count, 1, 1, length]),
                count: windows.count
            ))
            start += indices.count
        }
        self.buckets = buckets
        self.inverse = MLXArray(inverse)
    }

    func attend(_ q: MLXArray, _ k: MLXArray, _ v: MLXArray, heads: Int) -> MLXArray {
        let results = buckets.map { bucket in
            FLiToWeights.sdpa(
                q[bucket.indices], k[bucket.indices], v[bucket.indices],
                heads: heads, batch: bucket.count, mask: bucket.validKeys
            )
        }
        return MLX.concatenated(results, axis: 0)[inverse]
    }
}
