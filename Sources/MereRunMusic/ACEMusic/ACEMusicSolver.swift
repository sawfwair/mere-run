import Foundation
import MLX

enum ACEMusicSolver {
    /// Midpoint startup followed by variable-step Adams–Bashforth.
    static func integrate(
        _ initial: MLXArray, shift: Float, kind: ACEMusicOptions.Solver = .ab3,
        steps customSteps: Int? = nil,
        velocity: (MLXArray, Float, Int, Bool) throws -> MLXArray
    ) throws -> MLXArray {
        let steps = customSteps ?? kind.defaultSteps
        let grid = (0...steps).map { index -> Float in
            let t = 1 - Float(index) / Float(steps)
            return shift * t / (1 + (shift - 1) * t)
        }
        var state = initial
        var past: [(time: Float, value: MLXArray)] = []
        for (index, (start, end)) in zip(grid, grid.dropFirst()).enumerated() {
            try Task.checkCancellation()
            let width = start - end
            let value = try velocity(state, start, index, false)
            if kind != .ab3 {
                state = state - width * value
                eval(state)
                continue
            }
            past = [(start, value)] + past.prefix(2)
            let slope: MLXArray
            if past.count == 1 {
                let midpoint = state - (width / 2) * value
                eval(midpoint)
                slope = try velocity(midpoint, start - width / 2, index, true)
            } else {
                let coefficients = weights(past.map(\.time), start: start, end: end)
                slope = zip(coefficients, past).reduce(MLXArray.zeros(like: value)) { total, pair in
                    total + pair.0 * pair.1.value
                }
            }
            state = state - width * slope
            eval(state)
        }
        return state
    }

    static func weights(_ nodes: [Float], start: Float, end: Float) -> [Float] {
        let middle = (Double(start) + Double(end)) / 2
        let half = (Double(start) - Double(end)) / (2 * sqrt(3.0))
        return nodes.indices.map { index in
            let node = Double(nodes[index])
            let quadrature = [middle - half, middle + half].map { point in
                nodes.indices.filter { $0 != index }.reduce(1.0) { value, other in
                    value * (point - Double(nodes[other])) / (node - Double(nodes[other]))
                }
            }
            return Float((quadrature[0] + quadrature[1]) / 2)
        }
    }
}
