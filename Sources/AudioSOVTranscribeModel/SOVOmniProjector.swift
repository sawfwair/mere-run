import Foundation
import MLX
import MLXNN

/// Salesforce's Ultravox adapter from Whisper states to Gemma input embeddings.
package final class SOVOmniProjector: Module {
    @ModuleInfo(key: "ln_pre") var inputNorm: RMSNorm
    @ModuleInfo(key: "linear_1") var inputProjection: Linear
    @ModuleInfo(key: "ln_mid") var activationNorm: RMSNorm
    @ModuleInfo(key: "linear_2") var outputProjection: Linear

    let stackFactor: Int

    package init(audioWidth: Int, hiddenWidth: Int, outputWidth: Int, stackFactor: Int) {
        self.stackFactor = stackFactor
        let inputWidth = audioWidth * stackFactor
        _inputNorm.wrappedValue = RMSNorm(dimensions: inputWidth, eps: 1e-6)
        _inputProjection.wrappedValue = Linear(inputWidth, hiddenWidth, bias: false)
        _activationNorm.wrappedValue = RMSNorm(dimensions: hiddenWidth / 2, eps: 1e-6)
        _outputProjection.wrappedValue = Linear(hiddenWidth / 2, outputWidth, bias: false)
        super.init()
    }

    package func callAsFunction(_ states: MLXArray) -> MLXArray {
        let (batch, frames, width) = states.shape3
        let padding = (stackFactor - frames % stackFactor) % stackFactor
        let padded = concatenated([states, MLXArray.zeros([batch, padding, width], dtype: states.dtype)], axis: 1)
        let stacked = padded.reshaped(batch, (frames + padding) / stackFactor, width * stackFactor)
        let projection = inputProjection(inputNorm(stacked.asType(inputProjection.weight.dtype)))
        let halves = split(projection, parts: 2, axis: -1)
        return outputProjection(activationNorm(halves[0] * silu(halves[1])))
    }
}
