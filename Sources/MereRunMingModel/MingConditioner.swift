#if os(macOS)
// Adapted from ming-image-swift (MIT), Copyright (c) 2026 Xocialize.
// Prompt → the DiT's two conditioning streams, mirroring BailingMM2NativeForConditionalGeneration
// .get_condition_embeds_for_image_gen (reference modeling_bailingmm2.py):
//
//   ids   = chat-template(prompt) ++ [image_start, image_patch × 256, image_end]
//   embed = word_embeddings(ids) with the 256 patch rows replaced by the learnable query tokens
//   pos   = get_t_scale_rope_index (scale_factor 2): text 0…n (n prompt tokens + image_start),
//           query block t = h = n+1, w = n+1 − 127 + j (negative for short prompts), image_end n+2
//   LLM   = one causal forward; image_gate routes the 256 patch tokens
//   learnable  = hs[20] (post-norm) at the patch rows → proj_in → connector (non-causal) → proj_out  [256, 2560]
//   directvlm  = concat(hs[5], hs[12], hs[20]) over the n prompt tokens → proj_directvlm              [n, 3840]
//
// The T2I template is rendered directly (it is the processor's fixed system + HUMAN + ASSISTANT frame;
// goldens/tok_* carry the reference's rendered text and ids and gate it).
import Foundation
import MLX
import MLXNN
import Tokenizers

public struct MingPromptInputs: Sendable {
    public let ids: [Int]                    // prompt ids (may contain input-image blocks) ++ query block
    public let promptLength: Int             // n: every row before the appended query block (labels < 0)
    public let positions: [[Int]]            // 3 × ids.count (t, h, w)
    public let patchRange: Range<Int>        // the generation (query) block's patch rows
    public let inputImageRanges: [Range<Int>]// input-image patch rows, in order (Layer / edit)

    /// get_t_scale_rope_index (scale_factor 2) over every image block in order: the prompt's input images
    /// (ViT grids `inputGrids`, before the 2×2 merge) and the appended query block (grid [1, 2, 2·q]).
    /// Text before each block continues from (previous block's max t) + 1; a block's rows get
    /// t = 2·ti + textLen + stIdx, h = hi − (H−1)//2 + t, w = wi − (W−1)//2 + t (merged grid H×W).
    public init(promptIds: [Int], llm c: MingLLMConfig, inputGrids: [(t: Int, h: Int, w: Int)] = [], scale: Int = 16) {
        let q = scale * scale, merge = c.spatialMergeSize
        let all = promptIds + [c.imageStartToken] + Array(repeating: c.imagePatchToken, count: q) + [c.imageEndToken]
        ids = all
        promptLength = promptIds.count
        let grids = inputGrids + [(t: 1, h: 2, w: 2 * q)]
        var t: [Int] = [], h: [Int] = [], w: [Int] = []
        var ranges: [Range<Int>] = []
        var st = 0
        var lastMaxT: Int? = nil
        for g in grids {
            guard let ed = all[st...].firstIndex(of: c.imagePatchToken) else {
                preconditionFailure("prompt has fewer image blocks than grids")
            }
            let (lt, lh, lw) = (g.t, g.h / merge, g.w / merge)
            let textLen = ed - st
            let stIdx = lastMaxT.map { $0 + 1 } ?? 0
            for i in 0..<textLen { t.append(i + stIdx); h.append(i + stIdx); w.append(i + stIdx) }
            for ti in 0..<lt {
                let tIndex = ti * 2 + textLen + stIdx
                for hi in 0..<lh {
                    for wi in 0..<lw {
                        t.append(tIndex); h.append(hi - (lh - 1) / 2 + tIndex); w.append(wi - (lw - 1) / 2 + tIndex)
                    }
                }
            }
            lastMaxT = (lt - 1) * 2 + textLen + stIdx
            ranges.append(ed..<(ed + lt * lh * lw))
            st = ed + lt * lh * lw
        }
        if st < all.count {
            let stIdx = lastMaxT! + 1
            for i in 0..<(all.count - st) { t.append(i + stIdx); h.append(i + stIdx); w.append(i + stIdx) }
        }
        positions = [t, h, w]
        patchRange = ranges.last!
        inputImageRanges = Array(ranges.dropLast())
    }
}

public enum MingPromptTemplate {
    public static let systemPrompt = "你是一个友好的AI助手。"
    /// The processor's chat frame for a HUMAN turn + generation prompt. With an input image the processor
    /// writes "<IMAGE>" before the text and expands it to "<image>" + "<imagePatch>"×n + "</image>\n"
    /// (n = ViT grid t·h·w / 4) — BailingMM2Processor.apply_chat_template + _expand_image_tokens.
    public static func render(_ prompt: String, imageTokens: [Int] = []) -> String {
        let images = imageTokens.map { "<image>" + String(repeating: "<imagePatch>", count: $0) + "</image>\n" }.joined()
        return "<role>SYSTEM</role>\(systemPrompt)\n\ndetailed thinking off<|role_end|><role>HUMAN</role>\(images)\(prompt)<|role_end|><role>ASSISTANT</role>"
    }
}

public struct MingConditioning {
    public let learnable: MLXArray?      // [1, 256, 2560]
    public let directVLM: MLXArray?      // [1, n, 3840]
    public init(learnable: MLXArray?, directVLM: MLXArray?) { self.learnable = learnable; self.directVLM = directVLM }
}

/// Parity taps for the conditioning gate (nil in production).
public struct MingConditioningTaps {
    public var inputsEmbeds: MLXArray?
    public var hidden: [Int: MLXArray] = [:]
    public var connectorIn: MLXArray?, connectorOutLast: MLXArray?, connectorOutPreLast: MLXArray?
    public init() {}
}

public final class MingConditioner {
    public let llm: MingLLM
    public let connector: MingConnector
    public let glue: MingGlue
    public let llmConfig: MingLLMConfig
    /// Activation dtype. nil = the weights' dtype. `.float32` over bf16 weights ("mixed") runs the
    /// reference's fp32 math at bf16 memory: the checkpoint IS bf16, so fp32 goldens are exactly
    /// bf16 weights with f32 activations; MLX promotes each mixed matmul. The reference's own bf16
    /// conditioning sits relL2 ≈ 0.33 from its fp32 output (MoE routing sensitivity) — see §8.
    public var activationDtype: DType?

    public init(llm: MingLLM, connector: MingConnector, glue: MingGlue) {
        self.llm = llm; self.connector = connector; self.glue = glue; self.llmConfig = llm.config
    }

    public func inputs(promptIds: [Int], inputGrids: [(t: Int, h: Int, w: Int)] = []) -> MingPromptInputs {
        MingPromptInputs(promptIds: promptIds, llm: llmConfig, inputGrids: inputGrids, scale: glue.config.imgGenScales[0])
    }

    /// imageEmbeds: the input images' unit-norm ViT features [Σ tokens, hidden] in prompt order (Layer / edit).
    public func callAsFunction(_ inp: MingPromptInputs, imageEmbeds: MLXArray? = nil,
                               taps: UnsafeMutablePointer<MingConditioningTaps>? = nil) -> MingConditioning {
        let c = glue.config
        let ids = MLXArray(inp.ids.map { Int32($0) }).expandedDimensions(axis: 0)            // [1, N]
        // embeddings with every patch row replaced, in order: input-image features, then the query tokens
        // (the reference's masked_scatter of cat([vit_embeds, query_tokens]) over all image_patch rows)
        var emb = llm.embed(ids)
        if let a = activationDtype { emb = emb.asType(a) }
        let dtype = emb.dtype
        let pr = inp.patchRange
        var pieces: [MLXArray] = [], cursor = 0, used = 0
        for r in inp.inputImageRanges {
            guard let img = imageEmbeds else { preconditionFailure("prompt has image blocks but no imageEmbeds") }
            pieces.append(emb[0..., cursor..<r.lowerBound])
            pieces.append(img[used..<(used + r.count)].asType(dtype).expandedDimensions(axis: 0))
            used += r.count; cursor = r.upperBound
        }
        precondition(imageEmbeds == nil || used == imageEmbeds!.dim(0), "image features ≠ image tokens")
        pieces.append(emb[0..., cursor..<pr.lowerBound])
        pieces.append(glue.queryTokens.asType(dtype).expandedDimensions(axis: 0))
        pieces.append(emb[0..., pr.upperBound...])
        emb = concatenated(pieces, axis: 1)
        taps?.pointee.inputsEmbeds = emb
        let imageMask = ids .== MLXArray(Int32(llmConfig.imagePatchToken))

        let nL = llmConfig.numHiddenLayers
        var keep = Set(c.selectedHiddenStatesLayers)
        keep.insert(nL)
        if let taps { taps.pointee.hidden.removeAll(); keep.formUnion([0, 1, 2, nL - 1]) }
        let hs = llm.hiddenStates(inputsEmbeds: emb, positions: inp.positions, imageMask: imageMask, keep: keep)
        if let taps { taps.pointee.hidden = hs }

        var direct: MLXArray? = nil
        if c.useVlmDirectvlmCondition {
            let n = inp.promptLength
            let cat = concatenated(c.selectedHiddenStatesLayers.map { hs[$0]![0..., ..<n] }, axis: -1)
            direct = glue.directVLM(cat)
        }
        var learnable: MLXArray? = nil
        if c.useLearnableTokenCondition {
            let gen = hs[nL]![0..., pr]                                                     // [1, 256, 2048]
            let cin = glue.projIn(gen.asType(.float32)).asType(connectorDtype)
            let (last, pre) = connector(cin)
            taps?.pointee.connectorIn = cin; taps?.pointee.connectorOutLast = last; taps?.pointee.connectorOutPreLast = pre
            learnable = glue.projOut(last.asType(.float32))
            if c.connectorNorm { learnable = learnable! / maximum(sqrt((learnable! * learnable!).sum(axis: -1, keepDims: true)), MLXArray(Float(1e-12))) }
        }
        return MingConditioning(learnable: learnable, directVLM: direct)
    }

    var connectorDtype: DType { activationDtype ?? connector.norm.weight.dtype }
}

#endif
