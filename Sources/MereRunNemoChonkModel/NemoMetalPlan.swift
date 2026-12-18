#if os(macOS) && arch(arm64)
import Foundation
import Metal

/// Bind weights and scratch once. Only the absolute position, row count
/// and attention span change between submissions.
struct NemoMetalOperation {
    let pipelines: [MTLComputePipelineState]
    let buffers: [MTLBuffer]
    let threads: Int
    let input: Int
    let output: Int
    let mode: Mode
    var sparseOnly = false
    enum Mode { case rows, matrix, recurrence, scores, ranks, selection, hidden, head }

    func encode(_ encoder: MTLComputeCommandEncoder, position: Int, rows: Int) {
        let span = position + rows
        if sparseOnly && span <= 2048 { return }
        let batch = mode == .matrix || mode == .head
        encoder.setComputePipelineState(pipelines[batch ? rows.trailingZeroBitCount : 0])
        for (i, buffer) in buffers.enumerated() {
            let offset = mode == .head && i == 0 ? position * 3072 * 4 : 0
            encoder.setBuffer(buffer, offset: offset, index: i)
        }
        let width: Int
        switch mode {
        case .scores: width = min(2048, span)
        case .ranks, .selection: width = span
        case .hidden: width = position
        default: width = input
        }
        var shape = SIMD4<UInt32>(UInt32(rows), UInt32(position), UInt32(width), UInt32(output))
        encoder.setBytes(&shape, length: 16, index: 29)
        let n = threads * (batch || mode == .recurrence ? 1 : rows) * (mode == .scores || mode == .ranks ? width : 1)
        encoder.dispatchThreads(MTLSize(width: n, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }
}

final class NemoMetalPlan {
    let device: MTLDevice
    let pipelines: [String: MTLComputePipelineState]
    var buffers = [String: MTLBuffer]()
    var ops = [NemoMetalOperation]()
    var layer = ""

    init(device: MTLDevice, root: URL, draft: Bool) throws {
        self.device = device
        let source = NemoMetalSource.library
        let lib = try device.makeLibrary(source: source, options: nil)
        pipelines = try Dictionary(uniqueKeysWithValues: lib.functionNames.map {
            ($0, try device.makeComputePipelineState(function: lib.makeFunction(name: $0)!))
        })
        try NemoChonkCheckpoint.visit(root: root, metadataOnly: false, draft: draft) { tensor, data in
            let name = tensor.name
            if name.hasPrefix("vision") || name.hasPrefix("patch_") || name.hasPrefix("pre_mm") { return }
            buffers[name] = try data.withUnsafeBytes { ptr in
                guard let buffer = device.makeBuffer(bytes: ptr.baseAddress!, length: ptr.count, options: .storageModeShared)
                else { throw NemoChonkError("Metal allocation failed for \(name).") }
                return buffer
            }
        }
        let capacity = NemoMetalDecoder.capacity
        for (name, count) in [
            "ids": capacity + 1, "hidden": capacity*3072, "streams": 4*9216, "logits": 2*262144,
            "indexK": 4*128, "indexQ": 4*512, "indexNorm": 4*3072, "indexWeights": 4*4,
            "ranks": 4*capacity, "selected": 4*2048,
            "q": 4*4096, "k": 4*9216, "v": 4*4608, "cq": 4*3072, "ck": 4*9216, "cv": 4*4608,
            "dt": 4*24, "beta": 4*72, "gate": 4*1536, "factors": 4*96, "scores": 4*16*2048,
            "attended": 4*4096, "gated": 4*1536, "update": 4*3072, "norm": 4*3072,
            "shortcut": 4*3072, "dense": 4*12288, "shared": 4*3072, "router": 4*512,
            "slots": 40, "scales": 40, "latent": 4*768, "up": 40*4096, "down": 40*768,
            "routed": 4*3072, "pair": 4*6144, "residual": 4*3072, "draft": 3072
        ] { try allocate(name, count) }
    }

    func allocate(_ key: String, _ count: Int) throws {
        guard let buffer = device.makeBuffer(length: count * 4, options: .storageModeShared) else {
            throw NemoChonkError("Metal allocation failed for \(key).")
        }
        buffers[key] = buffer
    }

    func op(_ kernel: String, _ args: [String], _ threads: Int, _ input: Int = 0,
            _ output: Int = 0, mode: NemoMetalOperation.Mode = .rows) {
        let names = mode == .matrix || mode == .head ? [1, 2, 4].map { kernel + String($0) } : [kernel]
        ops.append(.init(pipelines: names.map { pipelines[$0]! }, buffers: args.map { buffers[$0]! },
                         threads: threads, input: input, output: output, mode: mode))
    }

    func matrix(_ x: String, _ weight: String, _ y: String, _ width: Int, _ height: Int, _ kind: String = "linear") {
        op(kind, [x, layer + weight + ".weight", y], height*32, width, height, mode: .matrix)
    }

    func read(_ name: String, _ target: String = "norm") {
        let reader = name == "shortcut_moe" ? "shortcut_moe_reader" : name + "_connection.reader"
        let norm = name == "shortcut_moe" ? "shortcut_moe_pre_norm" : name + "_norm"
        op("readWide", ["streams", layer + reader + ".read_logit", layer + norm + ".weight", target], 256)
    }

    func write(_ name: String, _ update: String, experts: Bool = false) {
        let prefix = layer + name + "_connection.writer."
        op("writeWide", ["streams", prefix + "discount.retention_logit", prefix + "write_logit",
                         update, "routed"], 3072, experts ? 1 : 0)
    }

    func moe() {
        matrix("shortcut", "gate", "router", 3072, 512, "router")
        op("route", ["router", layer + "router_biases", "slots", "scales"], 32)
        matrix("shortcut", "routed_expert_down_proj", "latent", 3072, 768)
        for (name, input, output, cols, rows) in [("w1", "latent", "up", 768, 4096), ("w2", "up", "down", 4096, 768)] {
            let prefix = layer + "experts.\(name).weight"
            op("expert", [input, prefix, prefix + "_scale", "slots", output], rows*10*32, cols, rows)
        }
        op("combine", ["down", "scales", layer + "routed_expert_norm.weight", "latent"], 256)
        matrix("latent", "routed_expert_up_proj", "routed", 768, 3072)
        matrix("norm", "shared_experts.w1", "dense", 3072, 4096, "square")
        matrix("dense", "shared_experts.w2", "shared", 4096, 3072)
    }

    func recurrent() throws {
        let a = layer + "attention."
        for (key, width) in [("q", 3072), ("k", 9216), ("v", 4608)] {
            matrix("norm", "attention.w" + key, key, 3072, width)
            try allocate(a + key, 8*width)
            op("conv", [key, a + key + "_conv1d.weight", a + key, "c" + key], width, width)
            if key != "v" { op("unit128", ["c" + key], width/4) }
        }
        matrix("norm", "attention.w_decay", "dt", 3072, 24)
        matrix("norm", "attention.w_beta", "beta", 3072, 72)
        op("gates", ["dt", "beta", a + "decay.dt_bias", a + "decay.A_log", "factors"], 24)
        try allocate(a + "state", 3*24*128*64)
        op("delta", ["cq", "ck", "cv", "factors", a + "state", "attended"], 24*64*32, mode: .recurrence)
        matrix("norm", "attention.wo_gate", "gate", 3072, 1536)
        op("gateNorm", ["attended", "gate", a + "o_norm.weight", "gated"], 768)
        matrix("gated", "attention.wo", "update", 1536, 3072)
    }

    func appendKV() throws {
        for key in ["k", "v"] {
            matrix("norm", "attention.w" + key, key, 3072, 256)
            try allocate(layer + key, NemoMetalDecoder.capacity*256/2)
        }
        op("appendKV", ["k", "v", layer + "k", layer + "v"], 256)
        let index = layer + "attention.indexer."
        try allocate(layer + "indexKeys", NemoMetalDecoder.capacity*128/2)
        matrix("norm", "attention.indexer.wk", "indexK", 3072, 128)
        op("indexKey", ["indexK", index + "k_norm.weight", index + "k_norm.bias", layer + "indexKeys"], 32)
    }

    func attention() {
        let start = ops.count
        let norm = layer + "attention.indexer.q_input_norm."
        op("indexNorm", ["norm", norm + "weight", norm + "bias", "indexNorm"], 256)
        matrix("indexNorm", "attention.indexer.wq_b", "indexQ", 3072, 512)
        matrix("norm", "attention.indexer.weights_proj", "indexWeights", 3072, 4)
        op("indexScores", ["indexQ", layer + "indexKeys", "indexWeights", "ranks"], 32, mode: .ranks)
        op("selectKeys", ["ranks", "selected"], 256, mode: .selection)
        for i in start..<ops.count { ops[i].sparseOnly = true }
        matrix("norm", "attention.wq", "q", 3072, 4096)
        op("score", ["q", layer + "k", "scores", "selected"], 16*32, mode: .scores)
        op("attend", ["scores", layer + "v", "attended", "selected"], 16*256)
        matrix("attended", "attention.wo", "update", 4096, 3072)
    }
}
#endif
