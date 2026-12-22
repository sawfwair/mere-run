import Foundation
import MLX

struct KandinskyImageSRTiles {
    let sourceSide: Int
    let outputSide: Int
    let rows: [Int]
    let columns: [Int]
    private let taper: [Float]
    private let resize: Resize?

    init(width: Int, height: Int, tileSize: Int, scale: Int, overlap: Double) {
        outputSide = tileSize
        sourceSide = tileSize / scale
        let stride = max(1, Int(Double(sourceSide) * (1 - overlap)))
        rows = Self.origins(length: height, side: sourceSide, stride: stride)
        columns = Self.origins(length: width, side: sourceSide, stride: stride)
        taper = (0..<tileSize).map { 0.5 - 0.5 * cos(2 * .pi * Float($0) / Float(tileSize)) }
        resize = scale == 1 ? nil : Resize(source: sourceSide, target: tileSize)
    }

    private static func origins(length: Int, side: Int, stride: Int) -> [Int] {
        let last = max(0, length - side)
        return Array(Swift.stride(from: 0, to: last, by: stride)) + [last]
    }

    func input(_ source: MLXArray, row: Int, column: Int) -> MLXArray {
        let y = MLXArray((rows[row]..<(rows[row] + sourceSide)).map { min($0, source.dim(2) - 1) })
        let x = MLXArray((columns[column]..<(columns[column] + sourceSide)).map { min($0, source.dim(3) - 1) })
        let crop = source.take(y, axis: 2).take(x, axis: 3)
        return resize?.apply(crop) ?? crop
    }

    func horizontalWindow(column: Int) -> [Float] { window(index: column, count: columns.count) }
    func verticalWindow(row: Int) -> [Float] { window(index: row, count: rows.count) }

    private func window(index: Int, count: Int) -> [Float] {
        var weights = taper
        let middle = outputSide / 2
        if index == 0 { weights.replaceSubrange(..<middle, with: repeatElement(1, count: middle)) }
        if index == count - 1 {
            weights.replaceSubrange(middle..., with: repeatElement(1, count: outputSide - middle))
        }
        return weights
    }

    // PyTorch bicubic uses half-pixel coordinates, replicated edges, and a = -0.75.
    private struct Resize {
        let indices: MLXArray
        let horizontal: MLXArray
        let vertical: MLXArray

        init(source: Int, target: Int) {
            var indices: [Int] = []
            var weights: [Float] = []
            for destination in 0..<target {
                let center = (Float(destination) + 0.5) * Float(source) / Float(target) - 0.5
                let start = Int(floor(center)) - 1
                for sample in start..<(start + 4) {
                    indices.append(min(source - 1, max(0, sample)))
                    weights.append(Self.cubic(abs(Float(sample) - center)))
                }
            }
            self.indices = MLXArray(indices).reshaped(target, 4)
            let coefficients = MLXArray(weights)
            horizontal = coefficients.reshaped(1, 1, 1, target, 4)
            vertical = coefficients.reshaped(1, 1, target, 4, 1)
        }

        func apply(_ input: MLXArray) -> MLXArray {
            let columns = (input.take(indices, axis: 3) * horizontal).sum(axis: 4)
            let rows = (columns.take(indices, axis: 2) * vertical).sum(axis: 3)
            return clip(rows, min: 0, max: 1)
        }

        private static func cubic(_ distance: Float) -> Float {
            let a: Float = -0.75
            if distance <= 1 {
                return ((a + 2) * distance - (a + 3)) * distance * distance + 1
            }
            return ((a * distance - 5 * a) * distance + 8 * a) * distance - 4 * a
        }
    }
}
