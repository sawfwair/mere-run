#if os(macOS)
// Adapted from ming-image-swift (MIT), Copyright (c) 2026 Xocialize.
// The learnable-token connector: a Qwen2 (1.5B shape) run as a NON-CAUSAL encoder over the 256 query
// hidden states (reference: `layer.self_attn.is_causal = False` + an all-ones 4-D mask, which is an
// additive constant, i.e. no mask), fed `inputs_embeds` and read at hidden_states[-1] = norm(final).
// Its embed_tokens is never used and is not loaded. Standard 1-D RoPE (positions 0..<L, NeoX halves).
//
// Plus the glue (mlp/model.safetensors): the 256 learnable query tokens, proj_in / proj_out around the
// connector, and proj_directvlm = diffusers RMSNorm(3·2048, eps 1e-5) + Linear → DiT width. The
// reference runs proj_directvlm in f32 (diffusers RMSNorm promotes a bf16 input against its f32 weight),
// so the glue stays f32 in every precision tier — it is 119 MB.
import Foundation
import MLX
import MLXFast
import MLXNN

final class MingConnectorAttention: Module {
    let nHeads: Int, nKV: Int, headDim: Int, theta: Float
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear

    init(_ c: MingConnectorConfig) {
        nHeads = c.numAttentionHeads; nKV = c.numKeyValueHeads; headDim = c.headDim; theta = Float(c.ropeTheta)
        _qProj.wrappedValue = Linear(c.hiddenSize, nHeads * headDim, bias: true)
        _kProj.wrappedValue = Linear(c.hiddenSize, nKV * headDim, bias: true)
        _vProj.wrappedValue = Linear(c.hiddenSize, nKV * headDim, bias: true)
        _oProj.wrappedValue = Linear(nHeads * headDim, c.hiddenSize, bias: false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let (B, L) = (x.dim(0), x.dim(1))
        var q = qProj(x).reshaped(B, L, nHeads, headDim).transposed(0, 2, 1, 3)
        var k = kProj(x).reshaped(B, L, nKV, headDim).transposed(0, 2, 1, 3)
        let v = vProj(x).reshaped(B, L, nKV, headDim).transposed(0, 2, 1, 3)
        q = MLXFast.RoPE(q, dimensions: headDim, traditional: false, base: theta, scale: 1, offset: 0)
        k = MLXFast.RoPE(k, dimensions: headDim, traditional: false, base: theta, scale: 1, offset: 0)
        let o = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v,
                                                  scale: 1 / Float(headDim).squareRoot(), mask: .none)
        return oProj(o.transposed(0, 2, 1, 3).reshaped(B, L, nHeads * headDim))
    }
}

final class MingConnectorLayer: Module {
    @ModuleInfo(key: "self_attn") var selfAttn: MingConnectorAttention
    @ModuleInfo(key: "mlp") var mlp: MingLLMMLP
    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: RMSNorm

    init(_ c: MingConnectorConfig) {
        _selfAttn.wrappedValue = MingConnectorAttention(c)
        _mlp.wrappedValue = MingLLMMLP(hidden: c.hiddenSize, intermediate: c.intermediateSize)
        _inputLayerNorm.wrappedValue = RMSNorm(dimensions: c.hiddenSize, eps: c.rmsNormEps)
        _postAttentionLayerNorm.wrappedValue = RMSNorm(dimensions: c.hiddenSize, eps: c.rmsNormEps)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let h = x + selfAttn(inputLayerNorm(x))
        return h + mlp(postAttentionLayerNorm(h))
    }
}

/// connector/ (`model.*` subtree minus embed_tokens).
public final class MingConnector: Module {
    public let config: MingConnectorConfig
    @ModuleInfo(key: "layers") var layers: [MingConnectorLayer]
    @ModuleInfo(key: "norm") var norm: RMSNorm

    public init(_ c: MingConnectorConfig) {
        config = c
        _layers.wrappedValue = (0..<c.numHiddenLayers).map { _ in MingConnectorLayer(c) }
        _norm.wrappedValue = RMSNorm(dimensions: c.hiddenSize, eps: c.rmsNormEps)
    }

    /// inputsEmbeds [B, L, hidden] → (last = norm(final) = hidden_states[-1], preLast = hidden_states[-2]).
    public func callAsFunction(_ inputsEmbeds: MLXArray) -> (last: MLXArray, preLast: MLXArray) {
        var h = inputsEmbeds
        var pre = h
        for layer in layers { pre = h; h = layer(h) }
        return (norm(h), pre)
    }
}

/// mlp/model.safetensors (keys remapped by MingWeights.loadGlue).
public final class MingGlue: Module {
    public let config: MingGlueConfig
    @ParameterInfo(key: "query_tokens") var queryTokens: MLXArray          // query_tokens_dict.16x16
    @ModuleInfo(key: "proj_in") var projIn: Linear
    @ModuleInfo(key: "proj_out") var projOut: Linear
    @ModuleInfo(key: "proj_directvlm_norm") var directNorm: RMSNorm       // proj_directvlm.0
    @ModuleInfo(key: "proj_directvlm_linear") var directLinear: Linear    // proj_directvlm.1

    public init(_ c: MingGlueConfig, llmHidden: Int, connectorHidden: Int) {
        precondition(c.imgGenScales == [16], "checkpoints ship one query scale (16×16)")
        config = c
        let s = c.imgGenScales[0]
        _queryTokens.wrappedValue = zeros([s * s, llmHidden])
        _projIn.wrappedValue = Linear(llmHidden, connectorHidden, bias: true)
        _projOut.wrappedValue = Linear(connectorHidden, c.diffusionCInputDim, bias: true)
        let dvDim = llmHidden * c.selectedHiddenStatesLayers.count
        _directNorm.wrappedValue = RMSNorm(dimensions: dvDim, eps: 1e-5)
        _directLinear.wrappedValue = Linear(dvDim, c.diffusionInnerDim, bias: true)
    }

    /// Direct-VLM stream: concatenated hidden states [B, n, 3·hidden] → [B, n, DiT dim], in f32.
    public func directVLM(_ concatenatedHidden: MLXArray) -> MLXArray {
        directLinear(directNorm(concatenatedHidden.asType(.float32)))
    }
}

#endif
