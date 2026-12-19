import MLX
import MLXNN

extension Weights {
    func convolve(_ x: MLXArray, _ key: String, _ cache: MixerCache) -> MLXArray {
        let w = self[key + "_conv1d.weight"]
        let history = w.dim(1) - 1
        let previous = cache.convolution[key] ?? MLXArray.zeros([history, x.dim(1)], dtype: x.dtype)
        let joined = concatenated([previous, x], axis: 0)
        cache.convolution[key] = joined[x.dim(0)...]
        var out = joined[..<x.dim(0)] * w[0..., 0]
        for i in 1...history {
            out = out + joined[i..<(i + x.dim(0))] * w[0..., i]
        }
        return silu(out)
    }

    static func unit(_ x: MLXArray) -> MLXArray {
        let f = x.asType(.float32)
        return f * rsqrt(square(f).sum(axis: -1, keepDims: true) + 1e-6)
    }

    /// State is [heads, key width, value width]. Each token decays once,
    /// performs three ordered delta updates, then reads the resulting state.
    static func delta(q: MLXArray, k: MLXArray, v: MLXArray, decay: MLXArray,
                      beta: MLXArray, cache: MixerCache) -> MLXArray {
        var memory = cache.state ?? MLXArray.zeros([q.dim(1), q.dim(2), v.dim(3)], dtype: .float32)
        var rows = [MLXArray]()
        for t in 0..<q.dim(0) {
            memory = memory * decay[t].reshaped(-1, 1, 1)
            for j in 0..<k.dim(2) {
                let key = k[t, 0..., j].expandedDimensions(axis: 1)
                let error = v[t, 0..., j].expandedDimensions(axis: 1) - matmul(key, memory)
                let correction = error * beta[t, 0..., j].reshaped(-1, 1, 1)
                memory = memory + key.swappedAxes(-1, -2) * correction
            }
            rows.append(matmul(q[t].expandedDimensions(axis: 1), memory).squeezed(axis: 1))
        }
        cache.state = memory
        return stacked(rows, axis: 0) / Float(q.dim(2)).squareRoot()
    }

    func recurrent(_ x: MLXArray, _ cache: MixerCache) -> MLXArray {
        let n = x.dim(0)
        let q = Self.unit(convolve(linear(x, "wq"), "q", cache).reshaped(n, 24, 128))
        let k = Self.unit(convolve(linear(x, "wk"), "k", cache).reshaped(n, 24, 3, 128))
        let v = convolve(linear(x, "wv"), "v", cache).reshaped(n, 24, 3, 64).asType(.float32)
        let dt = linear(x, "w_decay").asType(.float32) + self["decay.dt_bias"]
        let decay = exp(-exp(self["decay.A_log"].asType(.float32)) * softplus(dt))
        let beta = sigmoid(linear(x, "w_beta").asType(.float32)).reshaped(n, 24, 3)
        let y = Self.delta(q: q, k: k, v: v, decay: decay, beta: beta, cache: cache)
        let gated = y * silu(linear(x, "wo_gate").asType(.float32)).reshaped(n, 24, 64)
        let normalized = gated * rsqrt(square(gated).mean(axis: -1, keepDims: true) + 1e-5)
        let output = normalized.reshaped(n, -1) * self["o_norm.weight"]
        return linear(output.asType(x.dtype), "wo")
    }

    func sparse(_ x: MLXArray, _ cache: MixerCache, limit: Int = 2048) -> MLXArray {
        let n = x.dim(0)
        let index = group("indexer")
        func normalized(_ input: MLXArray, _ key: String) -> MLXArray {
            MLXFast.layerNorm(input, weight: index[key + ".weight"], bias: index[key + ".bias"], eps: 1e-6)
        }
        func append(_ previous: MLXArray?, _ values: MLXArray) -> MLXArray {
            previous.map { concatenated([$0, values], axis: 0) } ?? values
        }
        let keys = append(cache.keys, linear(x, "wk"))
        let values = append(cache.values, linear(x, "wv"))
        let indexKeys = append(cache.indexKeys, normalized(index.linear(x, "wk"), "k_norm"))
        cache.keys = keys
        cache.values = values
        cache.indexKeys = indexKeys
        let q = linear(x, "wq").reshaped(n, 16, 256)
        let iq = index.linear(normalized(x, "q_input_norm"), "wq_b").reshaped(n, 4, 128)
        let weights = index.linear(x, "weights_proj").asType(.float32)
        var rows = [MLXArray]()
        for t in 0..<n {
            let end = keys.dim(0) - n + t + 1
            let k, v: MLXArray
            if end > limit {
                // The common positive head scaling does not affect the ranking.
                let hits = maximum(matmul(iq[t], indexKeys[..<end].T).asType(.float32), 0)
                let score = matmul(weights[t], hits)
                let ids = argPartition(-score, kth: limit - 1, axis: 0)[..<limit]
                k = keys.take(ids, axis: 0)
                v = values.take(ids, axis: 0)
            } else {
                k = keys[..<end]
                v = values[..<end]
            }
            let scores = matmul(q[t], k.T).asType(.float32) / 16
            rows.append(matmul(softmax(scores, axis: -1).asType(v.dtype), v))
        }
        return linear(stacked(rows, axis: 0).reshaped(n, -1), "wo")
    }
}
