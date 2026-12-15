#if os(macOS) && arch(arm64)
import CryptoKit
import Foundation
import Metal
import os

/// Proposal-only network. Logits here never determine an emitted token.
package final class QwenMetalDraft {
    private struct Configuration: Decodable {
        struct Speculation: Decodable {
            let target_layer_ids: [Int]
            let block_size, mask_token_id, conv_kernel_size, conv_group_size, selector_rank, selector_top_k: Int
        }
        struct Rotary: Decodable {
            let rope_theta, partial_rotary_factor: Float
        }
        let architectures: [String]
        let dflash_config: Speculation
        let rope_parameters: Rotary
        let hidden_size, num_hidden_layers, num_attention_heads, num_key_value_heads: Int
        let head_dim, intermediate_size, sliding_window, vocab_size: Int
        let rms_norm_eps: Float
        let hidden_act: String

        var compatible: Bool {
            let spec = dflash_config
            return architectures == ["DFlash2DraftModel"] && hidden_size == 2048 && num_hidden_layers == 5
                && num_attention_heads == 16 && num_key_value_heads == 2 && head_dim == 128
                && intermediate_size == 6144 && sliding_window == 2048 && vocab_size == 248320
                && rms_norm_eps == 1e-6 && hidden_act == "silu"
                && rope_parameters.rope_theta == 10_000_000 && rope_parameters.partial_rotary_factor == 1
                && spec.target_layer_ids == [19, 23, 27, 31, 35] && spec.mask_token_id == 248077
                && spec.block_size == 8 && spec.conv_kernel_size == 2 && spec.conv_group_size == 16
                && spec.selector_rank == 256 && spec.selector_top_k == 16
        }
    }

    private struct VerifiedKey: Hashable, Sendable {
        let path: String
        let size: Int64
        let mtime: TimeInterval
        let expected: String
    }

    private static let verifiedChecksums = OSAllocatedUnfairLock(initialState: Set<VerifiedKey>())

    package static func validate(root: URL, expectedWeightsSHA256: String? = nil) throws {
        let configURL = root.appendingPathComponent("config.json")
        guard FileManager.default.fileExists(atPath: configURL.path) else {
            throw NativeMetalFailure("Missing DFlash2 config.json at \(root.path).")
        }
        let data = try Data(contentsOf: configURL)
        guard try JSONDecoder().decode(Configuration.self, from: data).compatible else {
            throw NativeMetalFailure("Expected the Qwen4 35B A3B DFlash2 draft checkpoint.")
        }
        let weightsURL = root.appendingPathComponent("model.safetensors")
        let attrs: [FileAttributeKey: Any]
        do {
            attrs = try FileManager.default.attributesOfItem(atPath: weightsURL.path)
        } catch {
            throw NativeMetalFailure("Missing DFlash2 model.safetensors at \(root.path).")
        }
        let size = (attrs[.size] as? NSNumber)?.int64Value ?? 0
        guard size >= 16 else {
            throw NativeMetalFailure("Corrupt DFlash2 model.safetensors at \(root.path) (file too small).")
        }
        if let expected = expectedWeightsSHA256?.lowercased(), !expected.isEmpty {
            let mtime = (attrs[.modificationDate] as? Date)?.timeIntervalSince1970 ?? 0
            let cacheKey = VerifiedKey(path: weightsURL.standardizedFileURL.path, size: size, mtime: mtime, expected: expected)
            let alreadyVerified = verifiedChecksums.withLock { $0.contains(cacheKey) }
            if !alreadyVerified {
                let actual = try sha256Hex(of: weightsURL)
                guard actual == expected else {
                    throw NativeMetalFailure(
                        "DFlash2 model.safetensors checksum mismatch at \(root.path) "
                            + "(expected \(expected.prefix(12))..., got \(actual.prefix(12))...)."
                    )
                }
                verifiedChecksums.withLock { _ = $0.insert(cacheKey) }
            }
        }
    }

    private static func sha256Hex(of url: URL) throws -> String {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        var hasher = SHA256()
        while let chunk = try handle.read(upToCount: 4 * 1024 * 1024), !chunk.isEmpty {
            hasher.update(data: chunk)
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    let context: [QwenMetalDispatch]
    let contextWaves: [[QwenMetalDispatch]]
    let proposals: [QwenMetalDispatch]
    let draftTokens: MTLBuffer
    let draftStep: MTLBuffer
    let acceptPrefill: QwenMetalDispatch
    let acceptVerify: QwenMetalDispatch
    let output: MTLBuffer
    let confidence: MTLBuffer
    let kvCaches: [MTLBuffer]

    init(plan: QwenMetalPlan, root: URL, features: MTLBuffer, draftBits: Int = 4) throws {
        let gpu = plan.weights.device
        let weights = try QwenMetalWeights(draft: root, device: gpu)
        let kernels = plan.kernels
        let batch = plan.maxBatch
        let hidden = try QwenMetalPlan.allocate(gpu, 2048*8)
        let normal = try QwenMetalPlan.allocate(gpu, 2048*batch)
        let contextInput = try QwenMetalPlan.allocate(gpu, 2048*batch)
        let dynamic = try QwenMetalPlan.allocate(gpu, 512*8)
        let cache = try (0..<5).map { _ in try QwenMetalPlan.allocate(gpu, 2056*256) }
        kvCaches = cache
        let ctxK = try (0..<5).map { _ in try QwenMetalPlan.allocate(gpu, 256*batch) }
        let ctxV = try (0..<5).map { _ in try QwenMetalPlan.allocate(gpu, 256*batch) }
        let q = plan.workspace[0], k = plan.workspace[1], v = plan.workspace[2]
        let attn = plan.workspace[3], transformed = plan.workspace[4]
        let gate = plan.workspace[6]
        let result = try QwenMetalPlan.allocate(gpu, 8)
        output = result
        var ops = [QwenMetalDispatch]()
        func op(_ name: String, _ count: Int, _ inputs: [MTLBuffer],
                _ shape: SIMD4<UInt32> = .zero, groupOverride: Int? = nil) throws {
            ops.append(try kernels.operation(name, count, inputs, shape, groupOverride: groupOverride))
        }
        func linearBF(_ key: String, _ x: MTLBuffer, _ y: MTLBuffer, _ cols: Int, _ rows: Int) throws {
            let matrix = try weights.tensor(key+".weight", [rows, cols])
            try op("draftMatrix", rows*32, [matrix, x, y], SIMD4(UInt32(cols), UInt32(rows), 0, 0))
        }
        func normFP32(_ key: String, _ x: MTLBuffer, _ y: MTLBuffer) throws {
            try op("draftNorm", 256, [x, weights.tensor(key+".weight", [2048]), y])
        }
        func normBF(_ key: String, _ x: MTLBuffer, _ y: MTLBuffer) throws {
            try op("draftNormBF", 256, [x, weights.tensor(key+".weight", [2048]), y])
        }
        let qTag = draftBits == 8 ? "Q8" : "Q4"
        let useMPP = kernels.hasMPP && draftBits == 4
        func linearQ(_ key: String, _ x: MTLBuffer, _ y: MTLBuffer, _ cols: Int, _ rows: Int, outBF: Bool) throws {
            let bufs = try weights.quantizedAffine([(key, rows)], width: cols, bits: draftBits)
            if useMPP && outBF {
                let packed = try plan.packGroupAffineQ4(bufs, rows: rows, cols: cols)
                let splits = cols >= 4096 ? 8 : 4
                let name = "mppDraftLinearQ4_S\(splits)_BF"
                try op(name, (rows / 32) * splits * 32, packed + [x, y],
                       SIMD4(UInt32(cols), UInt32(rows), 0, 0), groupOverride: splits * 32)
            } else {
                let name = "draftLinear\(qTag)\(outBF ? "BF" : "F")"
                try op(name, (rows / 2) * 32, bufs + [x, y], SIMD4(UInt32(cols), UInt32(rows), 0, 0), groupOverride: 128)
            }
        }
        try linearBF("fc", features, normal, 10240, 2048)
        let wave0 = ops; ops.removeAll()
        try normFP32("hidden_norm", normal, contextInput)
        let wave1 = ops; ops.removeAll()
        for index in 0..<5 {
            let prefix = "layers.\(index).self_attn."
            try linearBF(prefix+"k_proj", contextInput, ctxK[index], 2048, 256)
            ops[ops.count - 1].barrierAfter = false
            try linearBF(prefix+"v_proj", contextInput, ctxV[index], 2048, 256)
            ops[ops.count - 1].barrierAfter = (index == 4)
        }
        let wave2 = ops; ops.removeAll()
        for index in 0..<5 {
            let prefix = "layers.\(index).self_attn."
            try op("draftRotaryBF", 2*32, [
                ctxK[index], ctxV[index], weights.tensor(prefix+"k_norm.weight", [128]), cache[index],
                q, weights.tensor(prefix+"q_norm.weight", [128])
            ])
            ops[ops.count - 1].barrierAfter = (index == 4)
        }
        let wave3 = ops; ops.removeAll()
        contextWaves = [wave0, wave1, wave2, wave3]
        context = wave0 + wave1 + wave2 + wave3
        let embedding = Array(plan.steps[0].arguments.prefix(3))
        try op("draftEmbedBF", 2048, embedding + [hidden])
        for i in 0..<5 {
            let layer = "layers.\(i)."
            for attention in [true, false] {
                let prefix = layer + (attention ? "attention_conv." : "mlp_conv.")
                let base = try weights.tensor(prefix+"base_kernel", [2,2,2048])
                try normBF(layer + (attention ? "input_layernorm" : "post_attention_layernorm"), hidden, normal)
                try linearQ(prefix+"kernel_projection", normal, dynamic, 2048, 512, outBF: false)
                try op("dynamicFilterBF", 2048, [normal, dynamic, base, transformed], SIMD4(0, 1, 0, 0))
                if attention {
                    let attnPrefix = layer + "self_attn."
                    let qkvBufs = try weights.quantizedAffine([
                        (attnPrefix+"q_proj", 2048), (attnPrefix+"k_proj", 256), (attnPrefix+"v_proj", 256),
                    ], width: 2048, bits: draftBits)
                    try op("draftQKV\(qTag)", (2560 / 2) * 32, qkvBufs + [transformed, q, k, v], groupOverride: 128)
                    try op("draftRotaryBF", 18*32, [
                        k, v, weights.tensor(attnPrefix+"k_norm.weight", [128]), cache[i],
                        q, weights.tensor(attnPrefix+"q_norm.weight", [128])
                    ])
                    try op("draftAttentionBF", 16*256, [q, cache[i], attn])
                    try linearQ(attnPrefix+"o_proj", attn, normal, 2048, 2048, outBF: true)
                } else {
                    let gBufs = try weights.quantizedAffine([(layer+"mlp.gate_proj", 6144)], width: 2048, bits: draftBits)
                    let uBufs = try weights.quantizedAffine([(layer+"mlp.up_proj", 6144)], width: 2048, bits: draftBits)
                    if useMPP {
                        let packedG = try plan.packGroupAffineQ4(gBufs, rows: 6144, cols: 2048)
                        let packedU = try plan.packGroupAffineQ4(uBufs, rows: 6144, cols: 2048)
                        try op("mppDraftGateUpQ4", (6144 / 32) * 64, packedG + packedU + [transformed, gate],
                               groupOverride: 64)
                    } else {
                        try op("draftGateUp\(qTag)", 6144 * 32, gBufs + uBufs + [transformed, gate], groupOverride: 128)
                    }
                    try linearQ(layer+"mlp.down_proj", gate, normal, 6144, 2048, outBF: true)
                }
                try op("dynamicFilterBF", 2048, [normal, dynamic, base, hidden], SIMD4(1, 1, 0, 0))
            }
        }
        try normBF("norm", hidden, normal)
        // The drafter screens the first 98,304 entries into shortlist buckets over proposal positions 1..7,
        // skipping unused position 0 and avoiding a 3.15 MB logits write.
        let bucketCount = useMPP ? 12288 : 6144
        let bucketVals = try QwenMetalPlan.allocate(gpu, bucketCount * 7)
        let bucketIds = try QwenMetalPlan.allocate(gpu, bucketCount * 7)
        let topIds = try QwenMetalPlan.allocate(gpu, 16 * 8)
        let topVals = try QwenMetalPlan.allocate(gpu, 16 * 8)
        if useMPP {
            try op("mppDraftLmHeadShortlistQ4", (98304 / 32) * 64,
                   plan.lmHeadWeights + [normal, bucketVals, bucketIds], groupOverride: 64)
        } else {
            try op("draftLmHeadShortlist", 6144 * 256, plan.lmHeadWeights + [normal, bucketVals, bucketIds])
        }
        let confidence = try QwenMetalPlan.allocate(gpu, 8)
        self.confidence = confidence
        try op("draftSelectorBF", 128 * 256,
               [weights.tensor("candidate_selector.hidden_projection.weight", [256, 2048]), normal, q])
        try op(useMPP ? "rankDraftBuckets12K" : "rankDraftBuckets", 7 * 256, [bucketVals, bucketIds, topIds, topVals])
        let before = try weights.tensor("candidate_selector.predecessor_codebook", [248320, 256])
        let after = try weights.tensor("candidate_selector.successor_codebook", [248320, 256])
        try op("pathDraftBuckets", 256, [topVals, topIds, q, before, after, result, confidence])
        proposals = ops
        let dTokens = try QwenMetalPlan.allocate(gpu, 8)
        let dStep = try QwenMetalPlan.allocate(gpu, 2)
        draftTokens = dTokens
        draftStep = dStep
        acceptPrefill = try kernels.operation("acceptAndPrepareDraft", 32,
                                              [plan.prediction, dTokens, dStep],
                                              SIMD4(1, UInt32(QwenMetalDecoder.maxCapacity), 0, 0))
        acceptVerify = try kernels.operation("acceptAndPrepareDraft", 32,
                                             [plan.prediction, dTokens, dStep],
                                             SIMD4(0, UInt32(QwenMetalDecoder.maxCapacity), 0, 0))
    }
}
#endif
