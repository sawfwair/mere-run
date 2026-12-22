#if os(macOS)
// Adapted from ming-image-swift (MIT), Copyright (c) 2026 Xocialize.
// Remap checkpoint keys and tensor layouts before strictly loading each model.
import Foundation
import MLX
import MLXNN

public enum MingError: LocalizedError, CustomStringConvertible {
    case loading(String)
    case config(String)
    public var errorDescription: String? { description }
    public var description: String {
        switch self {
        case .loading(let s): return "load: \(s)"
        case .config(let s): return "config: \(s)"
        }
    }
}

public enum MingWeights {

    // MARK: shared

    /// Every *.safetensors shard in a directory, merged (lazy: nothing is read until eval).
    public static func loadShards(_ dir: URL) throws -> [String: MLXArray] {
        let files = try FileManager.default.contentsOfDirectory(at: dir.resolvingSymlinksInPath(), includingPropertiesForKeys: nil)
            .filter { $0.pathExtension == "safetensors" }.sorted { $0.lastPathComponent < $1.lastPathComponent }
        guard !files.isEmpty else { throw MingError.loading("no safetensors in \(dir.path)") }
        var out: [String: MLXArray] = [:]
        for f in files { out.merge(try MLX.loadArrays(url: f)) { a, _ in a } }
        return out
    }

    /// Two-way strict load + eval.
    public static func verifyAndLoad(_ model: Module, _ weights: [String: MLXArray], label: String) throws {
        let moduleKeys = Set(model.parameters().flattened().map(\.0))
        let fileKeys = Set(weights.keys)
        let missing = moduleKeys.subtracting(fileKeys).sorted()
        guard missing.isEmpty else {
            throw MingError.loading("\(label): checkpoint missing \(missing.count) module keys, e.g. "
                                    + missing.prefix(4).joined(separator: ", "))
        }
        let unused = fileKeys.subtracting(moduleKeys).sorted()
        guard unused.isEmpty else {
            throw MingError.loading("\(label): \(unused.count) unconsumed checkpoint keys, e.g. "
                                    + unused.prefix(4).joined(separator: ", "))
        }
        try model.update(parameters: ModuleParameters.unflattened(weights), verify: [.all])
        eval(model)
    }

    // MARK: pre-quantized snapshots (S6)
    //
    // A quantized tier keeps the bf16 snapshot's upstream key layout, with MLX affine `.scales` / `.biases` beside
    // each quantized `.weight` (packed uint32). The key remaps are prefix-based, so the siblings map like their
    // weight — the expert stacking included. Before the strict load, every module path that has `.scales` is
    // swapped for its quantized form; the bit width is read off the shapes (packed width · 32 / input dim) and
    // must agree with the component config's `quantization`.

    /// Cast floating arrays only — packed quantized weights (uint32) pass through.
    static func castFloat(_ v: MLXArray, _ dtype: DType?) -> MLXArray {
        guard let dtype, v.dtype.isFloatingPoint else { return v }
        return v.asType(dtype)
    }

    struct QuantizationConfig: Decodable {
        let bits: Int
        let groupSize: Int

        enum CodingKeys: String, CodingKey {
            case bits
            case groupSize = "group_size"
        }
    }

    static func quantizationConfig(_ dir: URL) throws -> QuantizationConfig? {
        struct Config: Decodable {
            let quantization: QuantizationConfig?
        }
        return try MingConfigs.load(Config.self, dir.appendingPathComponent("config.json")).quantization
    }

    /// Swap every module path that has `.scales` in `state` for its quantized form (shape-derived bits).
    static func quantizeStructure(_ model: Module, _ state: [String: MLXArray], dir: URL, label: String) throws {
        let paths = Set(state.keys.filter { $0.hasSuffix(".scales") && !$0.contains(".switch_mlp.") }.map { String($0.dropLast(".scales".count)) })
        guard !paths.isEmpty else { return }
        guard let q = try quantizationConfig(dir) else {
            throw MingError.loading("\(label): quantized tensors but no `quantization` in \(dir.lastPathComponent)/config.json")
        }
        var bitsByPath: [String: Int] = [:]
        for p in paths {
            guard let w = state[p + ".weight"], let sc = state[p + ".scales"] else {
                throw MingError.loading("\(label): \(p) has scales but no packed weight")
            }
            let inDim = sc.dim(-1) * q.groupSize
            let bits = w.dim(-1) * 32 / inDim
            guard bits == q.bits else {
                throw MingError.loading("\(label): \(p) packs \(bits)-bit, config says \(q.bits)")
            }
            bitsByPath[p] = bits
        }
        MLXNN.quantize(model: model) { path, m in
            guard let b = bitsByPath[path], m is Quantizable else { return nil }
            return (q.groupSize, b, .affine)
        }
        let swapped = model.leafModules().flattened().filter { bitsByPath[$0.0] != nil && $0.1 is Quantized }.count
        guard swapped == paths.count else {
            throw MingError.loading("\(label): \(paths.count) quantized paths in the checkpoint, \(swapped) swapped in the module")
        }
    }

    // MARK: DiT (transformer/)

    /// Upstream key → Swift module path (mirrors the z-image-swift remaps; see Transformer.swift header).
    static let ditKeyRemaps: [(prefix: String, replacement: String)] = [
        ("all_x_embedder.2-1.", "x_embedder."),
        ("all_final_layer.2-1.", "final_layer."),
        ("t_embedder.mlp.0.", "t_embedder.mlp_in."),
        ("t_embedder.mlp.2.", "t_embedder.mlp_out."),
        ("cap_embedder.0.", "cap_embedder_norm."),
        ("cap_embedder.1.", "cap_embedder_linear."),
    ]

    public static func remapDiTKey(_ key: String) -> String {
        var key = key
        for (prefix, replacement) in ditKeyRemaps where key.hasPrefix(prefix) {
            key = replacement + key.dropFirst(prefix.count)
            break
        }
        if key.hasPrefix("final_layer.adaLN_modulation.1.") {
            key = "final_layer.adaLN_linear." + key.dropFirst("final_layer.adaLN_modulation.1.".count)
        }
        return key
    }

    /// DiT from `<root>/transformer/`. `dtype` nil keeps the checkpoint's (bf16); fp32 for parity.
    public static func loadTransformer(root: URL, dtype: DType? = .bfloat16) throws -> MingDiffusionTransformer {
        let dir = root.appendingPathComponent("transformer")
        let config = try MingConfigs.load(MingDiTConfig.self, dir.appendingPathComponent("config.json"))
        let model = MingDiffusionTransformer(config: config)
        var state: [String: MLXArray] = [:]
        for (k, v) in try loadShards(dir) { state[remapDiTKey(k)] = castFloat(v, dtype) }
        try quantizeStructure(model, state, dir: dir, label: "DiT")
        try verifyAndLoad(model, state, label: "DiT")
        return model
    }

    // MARK: VAE (vae/)

    /// Causal-conv wrappers hold their Conv3d under `.conv`; the upstream Sequential(Upsample|ZeroPad2d,
    /// Conv2d) index 1 is our single-element array index 0.
    public static func sanitizeVAEKey(_ k: String) -> String {
        var key = k
        for name in ["conv_in", "conv_out", "conv1", "conv2", "conv_shortcut", "post_quant_conv", "quant_conv", "time_conv"] {
            key = key.replacingOccurrences(of: "\(name).weight", with: "\(name).conv.weight")
            key = key.replacingOccurrences(of: "\(name).bias", with: "\(name).conv.bias")
        }
        return key.replacingOccurrences(of: ".resample.1.", with: ".resample.0.")
    }

    static func vaeValue(_ key: String, _ v: MLXArray) -> MLXArray {
        if key.hasSuffix("gamma") { return v.reshaped([v.dim(0)]) }         // (C,1,1[,1]) → (C)
        if v.ndim == 5 { return v.transposed(0, 2, 3, 4, 1) }               // (O,I,kT,kH,kW) → (O,kT,kH,kW,I)
        if v.ndim == 4 { return v.transposed(0, 2, 3, 1) }                  // (O,I,kH,kW) → (O,kH,kW,I)
        return v
    }

    /// RGBA VAE from `<root>/vae/`. fp32 is the parity regime; bf16 halves the decode intermediates.
    public static func loadVAE(root: URL, dtype: DType = .float32) throws -> MingVAE {
        let dir = root.appendingPathComponent("vae")
        let config = try MingConfigs.load(MingVAEConfig.self, dir.appendingPathComponent("config.json"))
        let vae = MingVAE(config)
        var state: [String: MLXArray] = [:]
        for (raw, v) in try loadShards(dir) {
            let k = sanitizeVAEKey(raw)
            state[k] = vaeValue(k, v).asType(dtype)
        }
        try verifyAndLoad(vae, state, label: "VAE")
        vae.weightDtype = dtype
        return vae
    }

    // MARK: MLLM (mllm/) — the BailingMoeV2 text model only

    /// mllm key → MingLLM path; nil = deliberately not loaded for T2I: lm_head (conditioning reads hidden
    /// states), vision.* + linear_proj.* (reference-image path, S4), and the audio router.
    public static func mapLLMKey(_ k: String) -> String? {
        guard k.hasPrefix("model.model.") else { return nil }
        if k.contains(".mlp.audio_gate.") { return nil }
        return String(k.dropFirst("model.model.".count))
    }

    /// `layers.L.mlp.experts.E.P.weight` → ("layers.L.mlp.switch_mlp.P.weight", E)
    static func expertSlot(_ key: String) -> (stacked: String, expert: Int)? {
        guard let r = key.range(of: ".mlp.experts.") else { return nil }
        let rest = key[r.upperBound...]
        guard let dot = rest.firstIndex(of: "."), let e = Int(rest[..<dot]) else { return nil }
        return (String(key[..<r.lowerBound]) + ".mlp.switch_mlp." + rest[rest.index(after: dot)...], e)
    }

    public static func llmConfig(root: URL) throws -> MingLLMConfig {
        try MingConfigs.load(MingMLLMConfig.self, root.appendingPathComponent("mllm/config.json")).llmConfig
    }

    /// The LLM from `<root>/mllm/`, experts stacked into SwitchGLU [E, out, in]. Materializes layer by
    /// layer and drops each layer's 768 per-expert sources, so peak ≈ final size + one layer.
    public static func loadLLM(root: URL, dtype: DType = .bfloat16) throws -> MingLLM {
        let config = try llmConfig(root: root)
        let quantization = try quantizationConfig(root.appendingPathComponent("mllm"))
        let model = MingLLM(config, quantization: quantization)
        var raw = try loadShards(root.appendingPathComponent("mllm"))
        var state: [String: MLXArray] = [:]
        var experts: [String: [Int: String]] = [:]            // stacked key → expert → raw key
        for k in Array(raw.keys) {
            guard let mk = mapLLMKey(k) else { raw[k] = nil; continue }
            if let slot = expertSlot(mk) { experts[slot.stacked, default: [:]][slot.expert] = k; continue }
            state[mk] = castFloat(raw.removeValue(forKey: k)!, dtype)
        }
        eval(Array(state.values))
        let byLayer = Dictionary(grouping: experts.keys) { $0.components(separatedBy: ".mlp.")[0] }
        for layerKey in byLayer.keys.sorted() {
            var built: [MLXArray] = []
            for stackedKey in byLayer[layerKey]! {
                let slots = experts[stackedKey]!
                guard slots.count == config.numExperts else {
                    throw MingError.loading("LLM: \(stackedKey) has \(slots.count)/\(config.numExperts) experts")
                }
                let arr = castFloat(stacked((0..<config.numExperts).map { raw[slots[$0]!]! }, axis: 0), dtype)
                state[stackedKey] = arr; built.append(arr)
            }
            eval(built)
            for stackedKey in byLayer[layerKey]! { for rk in experts[stackedKey]!.values { raw[rk] = nil } }
        }
        try quantizeStructure(model, state, dir: root.appendingPathComponent("mllm"), label: "LLM")
        try verifyAndLoad(model, state, label: "LLM")
        return model
    }

    // MARK: vision encoder (mllm/ vision.* + linear_proj.*) — Layer / edit path

    public static func isVisionKey(_ k: String) -> Bool { k.hasPrefix("vision.") || k.hasPrefix("linear_proj.") }

    /// `linear_proj.{0,2}.*` → `linear_proj.fc{0,2}.*` (see MingLinearProj); `vision.*` unchanged.
    public static func mapVisionKey(_ k: String) -> String {
        if k.hasPrefix("linear_proj.0.") { return "linear_proj.fc0." + k.dropFirst("linear_proj.0.".count) }
        if k.hasPrefix("linear_proj.2.") { return "linear_proj.fc2." + k.dropFirst("linear_proj.2.".count) }
        return k
    }

    public static func loadVisionEncoder(root: URL, dtype: DType = .bfloat16) throws -> MingVisionEncoder {
        let config = try MingConfigs.load(MingMLLMConfig.self, root.appendingPathComponent("mllm/config.json"))
        let model = MingVisionEncoder(vision: config.visionConfig, llmHidden: config.llmConfig.hiddenSize)
        var state: [String: MLXArray] = [:]
        for (key, value) in try loadShards(root.appendingPathComponent("mllm")) where isVisionKey(key) {
            let mapped = mapVisionKey(key)
                .replacingOccurrences(of: "vision.merger.", with: "vision.patch_merger.")
                .replacingOccurrences(of: ".patch_merger.mlp.0.", with: ".patch_merger.mlp_0.")
                .replacingOccurrences(of: ".patch_merger.mlp.2.", with: ".patch_merger.mlp_2.")
            let tensor = key == "vision.patch_embed.proj.weight" ? value.transposed(0, 2, 3, 4, 1) : value
            state[mapped] = tensor.asType(dtype)
        }
        try verifyAndLoad(model, state, label: "vision")
        return model
    }

    // MARK: connector (connector/) + glue (mlp/)

    public static func mapConnectorKey(_ k: String) -> String? {
        guard k.hasPrefix("model."), k != "model.embed_tokens.weight" else { return nil }   // embeddings unused
        return String(k.dropFirst("model.".count))
    }

    public static func loadConnector(root: URL, dtype: DType = .bfloat16) throws -> MingConnector {
        let dir = root.appendingPathComponent("connector")
        let model = MingConnector(try MingConfigs.load(MingConnectorConfig.self, dir.appendingPathComponent("config.json")))
        var state: [String: MLXArray] = [:]
        for (k, v) in try loadShards(dir) { if let mk = mapConnectorKey(k) { state[mk] = castFloat(v, dtype) } }
        try quantizeStructure(model, state, dir: dir, label: "connector")
        try verifyAndLoad(model, state, label: "connector")
        return model
    }

    public static func mapGlueKey(_ k: String) -> String {
        if k == "query_tokens_dict.16x16" { return "query_tokens" }
        if k.hasPrefix("proj_directvlm.0.") { return "proj_directvlm_norm." + k.dropFirst("proj_directvlm.0.".count) }
        if k.hasPrefix("proj_directvlm.1.") { return "proj_directvlm_linear." + k.dropFirst("proj_directvlm.1.".count) }
        return k
    }

    public static func glueModule(root: URL) throws -> MingGlue {
        let glue = try MingConfigs.load(MingGlueConfig.self, root.appendingPathComponent("mlp/config.json"))
        let conn = try MingConfigs.load(MingConnectorConfig.self, root.appendingPathComponent("connector/config.json"))
        return MingGlue(glue, llmHidden: try llmConfig(root: root).hiddenSize, connectorHidden: conn.hiddenSize)
    }

    /// The glue always loads in f32 (the reference runs it in f32; 119 MB).
    public static func loadGlue(root: URL) throws -> MingGlue {
        let model = try glueModule(root: root)
        var state: [String: MLXArray] = [:]
        for (k, v) in try loadShards(root.appendingPathComponent("mlp")) { state[mapGlueKey(k)] = v.asType(.float32) }
        try verifyAndLoad(model, state, label: "glue")
        return model
    }

    static func loadConditioner(root: URL, dtype: DType) throws -> MingConditioner {
        MingConditioner(
            llm: try loadLLM(root: root, dtype: dtype),
            connector: try loadConnector(root: root, dtype: dtype),
            glue: try loadGlue(root: root)
        )
    }
}
#endif
