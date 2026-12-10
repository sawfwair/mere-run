import Foundation
import MLX
import MLXNN

final class QwenVisionBlock: Module {
  let blockIndex: Int
  @ModuleInfo(key: "norm1") private var norm1: any UnaryLayer
  @ModuleInfo(key: "norm2") private var norm2: any UnaryLayer
  @ModuleInfo(key: "attn") private var attention: QwenVisionAttention
  @ModuleInfo(key: "mlp") private var mlp: QwenVisionMLP

  init(configuration: QwenVisionConfiguration, blockIndex: Int, attentionScale: Float) {
    self.blockIndex = blockIndex
    func norm() -> any UnaryLayer {
      if configuration.usesRMSNorm {
        return RMSNorm(dimensions: configuration.embedDim, eps: configuration.eps)
      }
      return LayerNorm(dimensions: configuration.embedDim, eps: configuration.eps, bias: configuration.normBias)
    }
    self._norm1.wrappedValue = norm()
    self._norm2.wrappedValue = norm()
    self._attention.wrappedValue = QwenVisionAttention(
      embedDim: configuration.embedDim,
      numHeads: configuration.numHeads,
      scale: attentionScale
    )
    let hiddenDim = configuration.mlpHiddenDim
    self._mlp.wrappedValue = QwenVisionMLP(
      dim: configuration.embedDim,
      hiddenDim: hiddenDim,
      activation: configuration.hiddenAct,
      style: configuration.mlpStyle
    )
  }

  func callAsFunction(
    _ hiddenStates: MLXArray,
    rotaryEmbedding: (cos: MLXArray, sin: MLXArray)? = nil,
    attentionMask: MLXArray? = nil,
    cuSeqlens: MLXArray? = nil
  ) -> MLXArray {
    let norm1Output = norm1(hiddenStates)
    let attentionInput = norm1Output
    let attentionOutput = attention(
      attentionInput,
      rotaryEmbedding: rotaryEmbedding,
      attentionMask: attentionMask,
      cuSeqlens: cuSeqlens
    )
    let postAttention = hiddenStates + attentionOutput

    let norm2Input = postAttention
    let norm2Output = norm2(norm2Input)
    let mlpInput = norm2Output
    let mlpOutput = mlp(mlpInput)
    let blockOutput = postAttention + mlpOutput
    return blockOutput
  }
}
