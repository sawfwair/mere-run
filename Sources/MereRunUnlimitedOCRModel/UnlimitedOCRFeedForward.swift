import MLX

/// The same DeepSeek dense and sparse MLPs are used by Unlimited-OCR-2 and Unlimited-SVG.
package struct UnlimitedOCRFeedForward {
    private struct ExpertWeights {
        let gate: MLXArray
        let up: MLXArray
        let down: MLXArray
    }

    private let weights: UnlimitedOCRWeights
    private let moeLayers: Range<Int>
    private let expertsPerToken: Int
    private let experts: [ExpertWeights]

    package init(weights: UnlimitedOCRWeights, tensors: [String: MLXArray], moeLayers: Range<Int>,
                 expertCount: Int, expertsPerToken: Int) {
        self.weights = weights
        self.moeLayers = moeLayers
        self.expertsPerToken = expertsPerToken
        experts = moeLayers.map { layer in
            func stack(_ name: String) -> MLXArray {
                let result = stacked((0..<expertCount).map {
                    tensors["model.layers.\(layer).mlp.experts.\($0).\(name)_proj.weight"]!
                })
                eval(result)
                return result
            }
            return ExpertWeights(gate: stack("gate"), up: stack("up"), down: stack("down"))
        }
    }

    package func callAsFunction(_ x: MLXArray, layer: Int, prefix: String) -> MLXArray {
        guard moeLayers.contains(layer) else { return dense(x, prefix: prefix) }
        let scores = softmax(weights.linear(x.asType(.float32), prefix + ".gate"), axis: -1)
        let indices = argPartition(-scores, kth: expertsPerToken - 1, axis: -1)[.ellipsis, ..<expertsPerToken]
        // Both releases keep the selected softmax mass without renormalizing it.
        let routing = takeAlong(scores, indices, axis: -1)
        let layerWeights = experts[layer - moeLayers.lowerBound]
        func project(_ value: MLXArray, _ weight: MLXArray) -> MLXArray {
            gatherMM(value, weight.swappedAxes(-1, -2), rhsIndices: indices).squeezed(axis: -2)
        }
        let input = x.reshaped(x.dim(0), 1, 1, -1)
        let activated = UnlimitedOCRMath.silu(project(input, layerWeights.gate)) * project(input, layerWeights.up)
        let routed = project(activated.expandedDimensions(axis: -2), layerWeights.down)
        return UnlimitedOCRMath.mixExperts(routed, probabilities: routing) + dense(x, prefix: prefix + ".shared_experts")
    }

    private func dense(_ x: MLXArray, prefix: String) -> MLXArray {
        let gate = UnlimitedOCRMath.silu(weights.linear(x, prefix + ".gate_proj"))
        return weights.linear(gate * weights.linear(x, prefix + ".up_proj"), prefix + ".down_proj")
    }
}
