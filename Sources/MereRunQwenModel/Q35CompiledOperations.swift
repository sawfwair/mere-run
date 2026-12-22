import Foundation
import MereRunEnvironment
import MLX
import MLXNN

/// Owns compiled graphs for one request's MLX stream. The C++ compile cache
/// keys on its thread-local default stream, while Swift async inference uses
/// task-local streams. Sharing a compiled function across requests can reuse
/// a graph traced on another stream and insert cross-stream synchronization.
package final class Q35CompiledOperations: @unchecked Sendable {
    @TaskLocal private static var scoped: Q35CompiledOperations?
    private static let shared = Q35CompiledOperations()

    static var current: Q35CompiledOperations { scoped ?? shared }

    let stream = StreamOrDevice.default.stream
    let silu = compile(shapeless: true) { input in
        input * MLX.sigmoid(input)
    }
    let swiglu = compile(shapeless: true) { gate, up in
        (gate * MLX.sigmoid(gate)) * up
    }
    let preciseSwiglu = compile(shapeless: true) { hiddenStates, gate, normalized in
        let gate = gate.asType(.float32)
        let activated = gate * MLX.sigmoid(gate)
        return (activated * normalized.asType(.float32)).asType(hiddenStates.dtype)
    }
    let computeG = compile(shapeless: true) { aLog, activation, dtBias in
        let delta = softplus(activation.asType(.float32) + dtBias.asType(.float32).expandedDimensions(axes: [0, 1]))
        let decayBase = MLX.exp(aLog.asType(.float32)).expandedDimensions(axes: [0, 1])
        return MLX.exp(-decayBase * delta)
    }
    let computeCheckpointG = compile(shapeless: true) { aLog, activation, dtBias in
        // Released Qwen4 computes the projected step in checkpoint dtype before applying the FP32 decay base.
        let delta = softplus(activation + dtBias.expandedDimensions(axes: [0, 1]))
        let decayBase = MLX.exp(aLog.asType(.float32)).expandedDimensions(axes: [0, 1])
        return MLX.exp(-decayBase * delta)
    }

    package init() {}

    package func withScope<Result>(_ operation: () -> Result) -> Result {
        Self.$scoped.withValue(self, operation: operation)
    }

    static func withNewDefaultStream<Result>(
        scoped enabled: Bool = MereRunEnvironmentSwitch.isEnabled("MERERUN_Q35_SCOPED_COMPILE", default: false),
        isolation _: isolated (any Actor)? = #isolation,
        _ operation: () async throws -> Result
    ) async rethrows -> Result {
        try await Stream.withNewDefaultStream {
            guard enabled else { return try await operation() }
            return try await $scoped.withValue(Q35CompiledOperations(), operation: operation)
        }
    }

    package static func withDefaultStream<Result>(
        _ context: MLX.Stream.Context,
        scoped enabled: Bool,
        isolation _: isolated (any Actor)? = #isolation,
        _ operation: () async throws -> Result
    ) async rethrows -> Result {
        try await Stream.withDefaultStream(context) {
            guard enabled else { return try await operation() }
            return try await $scoped.withValue(Q35CompiledOperations(), operation: operation)
        }
    }
}

@inline(__always)
func q35Silu(_ input: MLXArray) -> MLXArray {
    Q35CompiledOperations.current.silu(input)
}
