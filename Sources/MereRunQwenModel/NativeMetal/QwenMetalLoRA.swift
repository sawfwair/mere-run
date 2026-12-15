#if os(macOS) && arch(arm64)
import Foundation
import Metal
import MLX

/// Runtime PEFT LoRA adapter for the native Metal Qwen4 decoder.
/// Loads `adapter_config.json` + `.safetensors` pairs once and attaches dynamic
/// GPU delta dispatches (`y += scale * (x @ A^T) @ B^T`) without reloading base weights.
package final class QwenMetalLoRA {
    private struct AdapterConfig: Decodable {
        let peft_type: String
        let r: Int
        let lora_alpha: Float
        let bias: String?
        let lora_bias: Bool?
        let fan_in_fan_out: Bool?
        let use_dora: Bool?
        let use_rslora: Bool?
        let rank_pattern: [String: Int]?
        let alpha_pattern: [String: Float]?
    }

    struct Pair {
        let siteKey: String
        let rank: Int
        let scale: Float
        let downA: MTLBuffer
        let upB: MTLBuffer
    }

    package let cacheKey: String
    let pairs: [Pair]

    package init(url: URL, scale: Double = 1.0, device: MTLDevice) throws {
        let configURL = url.deletingLastPathComponent().appendingPathComponent("adapter_config.json")
        guard FileManager.default.fileExists(atPath: configURL.path) else {
            throw NativeMetalFailure("Missing adapter_config.json next to LoRA weights at \(url.path).")
        }
        let config = try JSONDecoder().decode(AdapterConfig.self, from: Data(contentsOf: configURL))
        let useRSLoRA = config.use_rslora ?? false
        let baseScale = useRSLoRA
            ? (config.lora_alpha / sqrt(Float(config.r)))
            : (config.lora_alpha / Float(config.r))
        let multiplier = baseScale * Float(scale)
        guard config.peft_type == "LORA", (1...256).contains(config.r),
              config.lora_alpha > 0, multiplier.isFinite,
              (config.bias ?? "none") == "none", config.lora_bias != true,
              config.fan_in_fan_out != true, config.use_dora != true,
              config.rank_pattern?.isEmpty != false, config.alpha_pattern?.isEmpty != false else {
            throw NativeMetalFailure("Unsupported Qwen4 PEFT LoRA configuration at \(configURL.path).")
        }

        let weights = try MLX.loadArrays(url: url)
        let downSuffix = ".lora_A.weight"
        let downKeys = weights.keys.filter { $0.hasSuffix(downSuffix) }.sorted()
        guard !downKeys.isEmpty else {
            throw NativeMetalFailure("No .lora_A.weight tensors found in \(url.path).")
        }

        var loadedPairs: [Pair] = []
        loadedPairs.reserveCapacity(downKeys.count)
        for key in downKeys {
            let moduleKey = String(key.dropLast(downSuffix.count))
            let upKey = moduleKey + ".lora_B.weight"
            guard let downArr = weights[key], let upArr = weights[upKey] else {
                throw NativeMetalFailure("Missing matching .lora_B.weight for \(key).")
            }
            guard downArr.ndim == 2, upArr.ndim == 2,
                  downArr.dim(0) == config.r, upArr.dim(1) == config.r,
                  downArr.dtype.isFloatingPoint, upArr.dtype.isFloatingPoint else {
                throw NativeMetalFailure("Invalid LoRA tensor shape or dtype for \(key).")
            }
            let siteKey = Self.normalizeSiteKey(moduleKey)
            let aFloats = downArr.asType(.float32).asArray(Float.self)
            let bFloats = upArr.asType(.float32).asArray(Float.self)
            let downBuf = try QwenMetalPlan.allocate(device, aFloats.count)
            let upBuf = try QwenMetalPlan.allocate(device, bFloats.count)
            aFloats.withUnsafeBytes { raw in
                if let src = raw.baseAddress { memcpy(downBuf.contents(), src, raw.count) }
            }
            bFloats.withUnsafeBytes { raw in
                if let src = raw.baseAddress { memcpy(upBuf.contents(), src, raw.count) }
            }
            loadedPairs.append(Pair(
                siteKey: siteKey, rank: config.r, scale: multiplier,
                downA: downBuf, upB: upBuf
            ))
        }
        guard weights.count == loadedPairs.count * 2 else {
            throw NativeMetalFailure("Unexpected extra tensors in LoRA archive at \(url.path).")
        }
        self.cacheKey = "\(url.standardizedFileURL.path)@\(scale)"
        self.pairs = loadedPairs
    }

    static func normalizeSiteKey(_ raw: String) -> String {
        var key = raw
        if key.hasPrefix("base_model.model.") {
            key = String(key.dropFirst("base_model.model.".count))
        }
        if key.hasPrefix("language_model.") {
            key = String(key.dropFirst("language_model.".count))
        }
        if !key.hasPrefix("model.") && key.hasPrefix("layers.") {
            key = "model." + key
        }
        return key
    }

    func compileDispatches(for plan: QwenMetalPlan) throws -> [Int: [QwenMetalDispatch]] {
        var table: [Int: [QwenMetalDispatch]] = [:]
        for pair in pairs {
            guard let site = plan.loraSites[pair.siteKey] else {
                throw NativeMetalFailure("Unsupported Qwen4 native Metal LoRA target projection '\(pair.siteKey)'.")
            }
            guard pair.downA.length == pair.rank * site.inDim * 4,
                  pair.upB.length == site.outDim * pair.rank * 4 else {
                throw NativeMetalFailure(
                    "LoRA shape mismatch for '\(pair.siteKey)': expected in=\(site.inDim), out=\(site.outDim), r=\(pair.rank)."
                )
            }
            let downName = site.inputIsBF16 ? "loraDownBF" : "loraDownF32"
            let downOp = try plan.kernels.operation(
                downName, pair.rank * 256,
                [site.input, pair.downA, plan.loraScratch],
                SIMD4(UInt32(site.inDim), UInt32(pair.rank), 0, 0),
                groupOverride: 256
            )
            let upOp = try plan.kernels.operation(
                "loraUpAddF32", site.outDim,
                [plan.loraScratch, pair.upB, site.output],
                SIMD4(UInt32(pair.rank), UInt32(site.outDim), UInt32(site.outputStride), pair.scale.bitPattern)
            )
            table[site.afterStepIndex, default: []].append(contentsOf: [downOp, upOp])
        }
        return table
    }
}
#endif
