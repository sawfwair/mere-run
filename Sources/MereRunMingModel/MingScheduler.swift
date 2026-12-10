#if os(macOS)
// Adapted from ming-image-swift (MIT), Copyright (c) 2026 Xocialize.
// FlowMatchEuler as the reference pipeline ACTUALLY runs it — a STATIC shift (scheduler_config
// `shift`, 6.0) at every resolution.
//
// Reference quirk (verified against goldens/sched: the 256² and 1024² tables are identical):
// generator.py enables dynamic shifting with `noise_scheduler.config['use_dynamic_shifting'] = True`,
// an ITEM assignment on diffusers' FrozenDict. That updates the dict but not the attribute
// `config.use_dynamic_shifting` that `set_timesteps` reads, so the pipeline's resolution-dependent
// `mu` (max_shift 1.15/1.35) is computed and then ignored. The port matches behaviour, not intent.
//
// Numerics mirror diffusers bit-for-bit: np.linspace(1000, 0, N) in f64 → /1000 → shift·s/(1+(shift−1)s)
// in f64 → f32; timesteps = σ_f32 · 1000 in f32; a trailing σ = 0 is appended. The DiT's time input
// is the pipeline's (1000 − timestep)/1000 in f32, and a step is x + (σ[i+1] − σ[i]) · (−v).
// Because σ_min = 0, the LAST step has σ = σ_next = 0: its forward is a no-op (dt = 0), so
// `effectiveSteps` stops before it.
import Foundation
import MLX

public struct MingSchedulerConfig: Codable, Sendable {
    public var numTrainTimesteps: Int
    public var shift: Double
    enum CodingKeys: String, CodingKey { case numTrainTimesteps = "num_train_timesteps", shift }
}

public struct MingScheduler: Sendable {
    public let sigmas: [Float]       // steps + 1 (trailing 0)
    public let timesteps: [Float]    // steps
    public let numTrainTimesteps: Int

    public init(steps: Int, shift: Double = 6.0, numTrainTimesteps: Int = 1000) {
        precondition(steps >= 1)
        self.numTrainTimesteps = numTrainTimesteps
        let T = Double(numTrainTimesteps)
        // np.linspace(T, 0, steps): y[i] = i·step + start, endpoint forced to stop
        let step = steps > 1 ? (0.0 - T) / Double(steps - 1) : 0
        var s: [Float] = []
        for i in 0..<steps {
            let t = (steps > 1 && i == steps - 1) ? 0.0 : Double(i) * step + T
            let sigma = t / T
            s.append(Float(shift * sigma / (1 + (shift - 1) * sigma)))
        }
        self.timesteps = s.map { $0 * Float(numTrainTimesteps) }
        self.sigmas = s + [0]
    }

    public init(config: MingSchedulerConfig, steps: Int) {
        self.init(steps: steps, shift: config.shift, numTrainTimesteps: config.numTrainTimesteps)
    }

    /// Steps that move the latent (dt ≠ 0). The reference runs all `timesteps.count` forwards; the
    /// trailing σ = 0 → 0 step is skipped here with a bit-identical result.
    public var effectiveSteps: Int { (0..<timesteps.count).filter { sigmas[$0 + 1] != sigmas[$0] }.count }

    /// The DiT time input for step i: (1000 − timestep) / 1000 in f32.
    public func ditTime(_ i: Int) -> Float {
        let T = Float(numTrainTimesteps)
        return (T - timesteps[i]) / T
    }

    /// Euler update in f32: x + (σ[i+1] − σ[i]) · (−v).
    public func step(_ i: Int, sample: MLXArray, modelOutput v: MLXArray) -> MLXArray {
        let dt = sigmas[i + 1] - sigmas[i]
        return sample.asType(.float32) + MLXArray(dt) * (-v.asType(.float32))
    }
}

#endif
