import Foundation
import MLX
import MereRunTensor

package struct NemoChonkError: LocalizedError {
    package let errorDescription: String?
    package init(_ detail: String) { errorDescription = "NemoChonk: \(detail)" }
}

/// This layout describes the 95B-A7B Preview release, including its Megatron
/// layer numbers. Other Mistral checkpoints also ship a params.json.
package enum NemoChonkCheckpoint {
    package static let shards = (1...4).map { "consolidated-0000\($0)-of-00004.safetensors" }
    static let pattern = Array("M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-")
    struct Parameters: Decodable {
        let dim, n_layers, n_heads, head_dim, n_kv_heads, vocab_size, hidden_dim: Int
        let hybrid_layer_pattern, ffn_type, nope: String
        let norm_eps, squared_relu_tanh_clamp_scale: Float
        let gdp: GDP
        let moe: MoE
        let dsa: DSA
        let vision_encoder: Vision
        let residual: Residual
        struct GDP: Decodable {
            let n_qk_heads, n_v_heads, qk_head_dim, v_head_dim, conv_kernel_size, num_householder: Int
        }
        struct MoE: Decodable {
            let num_experts, num_experts_per_tok, num_shared_experts, expert_latent_dim, expert_hidden_dim: Int
            let routed_scale: Float
            let shortcut_moe_pos1, expert_latent_rms_norm: Bool
            let router_bias_space, renorm_strategy: String
        }
        struct DSA: Decodable { let n_heads, head_dim, topk, rope_head_dim: Int }
        struct Vision: Decodable { let patch_size, spatial_merge_size, hidden_size, num_hidden_layers, num_attention_heads: Int }
        struct Residual: Decodable {
            let wide_residual: Wide
            struct Wide: Decodable {
                let num_residuals: Int
                let retention: Retention
                struct Retention: Decodable { let max_forget: Float }
            }
        }
    }

    package static func validateParameters(root: URL) throws {
        let p = try JSONDecoder().decode(Parameters.self, from: Data(contentsOf: root.appendingPathComponent("params.json")))
        let g = p.gdp, m = p.moe, a = p.dsa, v = p.vision_encoder
        guard Array(p.hybrid_layer_pattern) == pattern, p.n_layers == pattern.count,
              p.dim == 3072, p.vocab_size == 262144, p.hidden_dim == 12288,
              p.norm_eps == 1e-5, p.ffn_type == "squared_relu", p.squared_relu_tanh_clamp_scale == 16,
              p.n_heads == 16, p.head_dim == 256, p.n_kv_heads == 1, p.nope == "nope",
              a.n_heads == 4, a.head_dim == 128, a.topk == 2048, a.rope_head_dim == 0,
              g.n_qk_heads == 24, g.n_v_heads == 24, g.qk_head_dim == 128,
              g.v_head_dim == 64, g.conv_kernel_size == 4, g.num_householder == 3,
              m.num_experts == 512, m.num_experts_per_tok == 10, m.num_shared_experts == 1,
              m.expert_latent_dim == 768, m.expert_hidden_dim == 4096, m.routed_scale == 3.16,
              m.shortcut_moe_pos1, m.expert_latent_rms_norm, m.router_bias_space == "score",
              m.renorm_strategy == "NORMALIZED_SIGMOID",
              p.residual.wide_residual.num_residuals == 3, p.residual.wide_residual.retention.max_forget == 0.1,
              v.patch_size == 14, v.spatial_merge_size == 2, v.hidden_size == 2048,
              v.num_hidden_layers == 30, v.num_attention_heads == 16 else {
            throw NemoChonkError("Expected the original Nano 95B-A7B Preview configuration.")
        }
    }

    package static func validate(root: URL) throws {
        _ = try read(root: root, metadataOnly: true)
    }

    struct Index: Decodable { let weight_map: [String: String] }

    /// Check the entire layout before allocating large buffers.
    static func read(root: URL, metadataOnly: Bool = false) throws -> [String: MLXArray] {
        var result = [String: MLXArray]()
        try visit(root: root, metadataOnly: metadataOnly, draft: false) { tensor, buffer in
            let shape = tensor.keys.count == 1 ? tensor.shape : [tensor.keys.count] + tensor.shape
            let array = MLXArray(buffer, shape, dtype: tensor.dtype)
            result[tensor.name] = tensor.packed ? array.view(dtype: .uint32) : array
        }
        return result
    }

    static func visit(root: URL, metadataOnly: Bool, draft: Bool, include: (Tensor) -> Bool = { _ in true },
                      consume: (Tensor, Data) throws -> Void) throws {
        try validateParameters(root: root)
        if draft {
            struct DraftConfig: Decodable {
                struct Head: Decodable {
                    let n_layers, depth: Int
                    let target_activation_layers, norm_strategy, nope: String
                    let is_moe, shortcut_moe: Bool
                    let dsa: Parameters.DSA
                }
                let mtp: Head
            }
            let file = try Data(contentsOf: root.appendingPathComponent("params.json"))
            let head = try JSONDecoder().decode(DraftConfig.self, from: file).mtp
            guard head.n_layers == 1, head.depth == 3, head.norm_strategy == "megatron",
                  head.target_activation_layers == "-1", head.nope == "nope", head.shortcut_moe,
                  head.is_moe, head.dsa.topk == 2048, head.dsa.rope_head_dim == 0 else {
                throw NemoChonkError("Unsupported MTP configuration.")
            }
        }
        let url = root.appendingPathComponent("consolidated.safetensors.index.json")
        let index = try JSONDecoder().decode(Index.self, from: Data(contentsOf: url)).weight_map
        var files = [String: FileHandle]()
        defer { for handle in files.values { try? handle.close() } }
        var headers = [String: [String: SafetensorsStreamingLoader.TensorMetadata]]()
        for name in shards {
            let shard = root.appendingPathComponent(name)
            headers[name] = try SafetensorsStreamingLoader.metadata(url: shard)
            if !metadataOnly { files[name] = try FileHandle(forReadingFrom: shard) }
        }
        let layout = expectedTensors(draft: draft)
        for tensor in layout {
            for name in tensor.keys {
                guard let file = index[name], let header = headers[file]?[name],
                      header.shape == tensor.shape, header.dtype == tensor.dtype,
                      header.endOffset - header.startOffset == tensor.bytes else {
                    throw NemoChonkError("Missing or incompatible tensor \(name).")
                }
            }
        }
        if metadataOnly { return }
        func load(_ tensor: Tensor) throws {
            var buffer = tensor.keys.count == 1 ? Data() : Data(capacity: tensor.bytes * tensor.keys.count)
            for name in tensor.keys {
                guard let file = index[name], let header = headers[file]?[name], let handle = files[file] else {
                    throw NemoChonkError("Missing shard for \(name).")
                }
                try handle.seek(toOffset: UInt64(header.startOffset))
                guard let data = try handle.read(upToCount: tensor.bytes), data.count == tensor.bytes else {
                    throw NemoChonkError("Truncated tensor \(name).")
                }
                if tensor.keys.count == 1 { buffer = data } else { buffer.append(data) }
            }
            try consume(tensor, buffer)
        }
        for tensor in layout where include(tensor) {
            try Task.checkCancellation()
            #if canImport(ObjectiveC)
            // FileHandle can retain autoreleased reads for the whole synchronous
            // load. Drain each group once the backend has copied its bytes.
            try autoreleasepool { try load(tensor) }
            #else
            try load(tensor)
            #endif
        }
    }
}

extension NemoChonkCheckpoint {
    struct Tensor {
        let name: String
        let keys: [String]
        let shape: [Int]
        let dtype: DType
        var bytes: Int { shape.reduce(dtype.size, *) }
        var isVision: Bool {
            name.hasPrefix("vision_encoder.") || name.hasPrefix("vision_language_adapter.")
                || name.hasPrefix("patch_merger.") || name.hasPrefix("pre_mm_projector_norm.")
        }
        var packed: Bool { dtype == .uint8 && name.hasSuffix(".weight") }
    }

    static func expectedTensors(draft: Bool = false) -> [Tensor] {
        var tensors = [Tensor]()
        var prefix = ""
        func add(_ name: String, _ shape: [Int], _ dtype: DType = .bfloat16) {
            let key = prefix + name
            tensors.append(Tensor(name: key, keys: [key], shape: shape, dtype: dtype))
        }
        func connection(_ name: String) {
            add(name + "_norm.weight", [3072])
            add(name + "_connection.reader.read_logit", [3])
            add(name + "_connection.writer.write_logit", [3])
            add(name + "_connection.writer.discount.retention_logit", [3])
        }
        func experts(_ name: String, _ shape: [Int]) {
            let keys = (0..<512).map { prefix + "experts.\($0)." + name }
            tensors.append(Tensor(name: prefix + "experts." + name, keys: keys, shape: shape, dtype: .uint8))
        }
        add("tok_embeddings.weight", [262144, 3072])
        add("output.weight", [262144, 3072])
        add("norm.weight", [3072])
        add("wide_residual_readout.read_logit", [3])
        add("vision_encoder.patch_conv.weight", [2048, 3, 14, 14])
        add("vision_encoder.ln_pre.weight", [2048])
        add("pre_mm_projector_norm.weight", [2048])
        add("patch_merger.merging_layer.weight", [2048, 8192])
        add("vision_language_adapter.w_in.weight", [3072, 2048])
        add("vision_language_adapter.w_out.weight", [3072, 3072])
        for i in 0..<30 {
            prefix = "vision_encoder.transformer.layers.\(i)."
            for w in ["wq", "wk", "wv", "wo"] { add("attention.\(w).weight", [2048, 2048]) }
            add("attention_norm.weight", [2048])
            add("ffn_norm.weight", [2048])
            add("feed_forward.w1.weight", [6144, 2048])
            add("feed_forward.w2.weight", [2048, 6144])
            add("feed_forward.w3.weight", [6144, 2048])
        }
        for (i, kind) in pattern.enumerated() {
            if kind == "E" { continue }
            prefix = "layers.\(i)."
            if kind == "-" {
                connection("ffn")
                add("ffn.ffn.w1.weight", [12288, 3072])
                add("ffn.ffn.w2.weight", [3072, 12288])
                continue
            }
            connection("attention")
            if kind == "M" {
                for (name, width) in [("q", 3072), ("k", 9216), ("v", 4608)] {
                    add("attention.w\(name).weight", [width, 3072])
                    add("attention.\(name)_conv1d.weight", [width, 4])
                }
                add("attention.w_decay.weight", [24, 3072])
                add("attention.w_beta.weight", [72, 3072])
                add("attention.decay.A_log", [24])
                add("attention.decay.dt_bias", [24])
                add("attention.wo_gate.weight", [1536, 3072])
                add("attention.o_norm.weight", [1536])
                add("attention.wo.weight", [3072, 1536])
            } else {
                add("attention.wq.weight", [4096, 3072])
                add("attention.wk.weight", [256, 3072])
                add("attention.wv.weight", [256, 3072])
                add("attention.wo.weight", [3072, 4096])
                add("attention.indexer.wq_b.weight", [512, 3072])
                add("attention.indexer.wk.weight", [128, 3072])
                add("attention.indexer.weights_proj.weight", [4, 3072])
                for suffix in ["weight", "bias"] {
                    add("attention.indexer.q_input_norm." + suffix, [3072])
                    add("attention.indexer.k_norm." + suffix, [128])
                }
            }
            if pattern[i + 1] == "E" {
                connection("ffn")
                add("shortcut_moe_reader.read_logit", [3])
                add("shortcut_moe_pre_norm.weight", [3072])
                add("router_biases", [512], .float32)
                add("gate.weight", [512, 3072])
                add("routed_expert_down_proj.weight", [768, 3072])
                add("routed_expert_norm.weight", [768])
                add("routed_expert_up_proj.weight", [3072, 768])
                add("shared_experts.w1.weight", [4096, 3072])
                add("shared_experts.w2.weight", [3072, 4096])
                experts("w1.weight", [4096, 384])
                experts("w1.weight_scale", [4096, 24])
                experts("w2.weight", [768, 2048])
                experts("w2.weight_scale", [768, 128])
            }
        }
        if draft {
            // The head uses the same sparse mixer and shortcut MoE as layer 5
            // with a single residual instead of the three wide streams.
            prefix = ""
            for norm in ["mtp_norm_e", "mtp_norm_h", "mtp_norm"] { add(norm + ".weight", [3072]) }
            add("mtp_linear.weight", [3072, 6144])
            for tensor in tensors where tensor.name.hasPrefix("layers.5.")
                && !tensor.name.contains("_connection.") && !tensor.name.contains("shortcut_moe_reader.") {
                func draftKey(_ key: String) -> String { "mtp_layers.0." + key.dropFirst("layers.5.".count) }
                tensors.append(Tensor(name: draftKey(tensor.name), keys: tensor.keys.map(draftKey),
                                      shape: tensor.shape, dtype: tensor.dtype))
            }
        }
        return tensors
    }
}
