import Foundation

package enum KandinskyImageSRError: LocalizedError {
    case configuration(String)
    case tensor(String)
    case input(String)

    package var errorDescription: String? {
        switch self {
        case .configuration(let detail): return "Invalid Kandinsky ImageSR configuration: \(detail)"
        case .tensor(let key): return "Missing or incompatible Kandinsky ImageSR weight: \(key)"
        case .input(let detail): return "Invalid Kandinsky ImageSR input: \(detail)"
        }
    }
}

package struct KandinskyImageSROptions {
    package let scale: Int
    package let creativity: Int

    package init(scale: Int = 4, creativity: Int = 4) throws {
        guard [1, 2, 4].contains(scale) else { throw KandinskyImageSRError.input("scale must be 1, 2, or 4.") }
        guard (0...8).contains(creativity) else { throw KandinskyImageSRError.input("creativity must be 0 through 8.") }
        self.scale = scale
        self.creativity = creativity
    }

    package var timestep: Float {
        let presets: [Float]
        switch scale {
        case 1: presets = [0.005, 0.015, 0.025, 0.035, 0.05, 0.07, 0.086, 0.10, 0.118]
        case 2: presets = [0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.30]
        default: presets = [0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38]
        }
        return presets[creativity]
    }
}

package struct KandinskyImageSRConfiguration: Decodable {
    let axesDims: [Int]
    package let bakedLatentSize: Int
    let bakedTimesteps: [Float]
    let ffDim: Int
    package let inVisualDim: Int
    let modelDim: Int
    let numVisualBlocks: Int
    let outVisualDim: Int
    let patchSize: [Int]
    let timeDim: Int
    let attentionType: String
    let visualCond: Bool
    let bakedVisualModulation: Bool

    private enum CodingKeys: String, CodingKey {
        case axesDims = "axes_dims"
        case bakedLatentSize = "baked_latent_size"
        case bakedTimesteps = "baked_timesteps"
        case ffDim = "ff_dim"
        case inVisualDim = "in_visual_dim"
        case modelDim = "model_dim"
        case numVisualBlocks = "num_visual_blocks"
        case outVisualDim = "out_visual_dim"
        case patchSize = "patch_size"
        case timeDim = "time_dim"
        case attentionType = "attention_type"
        case visualCond = "visual_cond"
        case bakedVisualModulation = "baked_visual_modulation"
    }

    var headDim: Int { axesDims.reduce(0, +) }
    var headCount: Int { modelDim / headDim }

    func validate() throws {
        guard axesDims.count == 3, axesDims.allSatisfy({ $0 > 0 && $0 <= 128 && $0.isMultiple(of: 2) }),
              modelDim > 0, modelDim.isMultiple(of: headDim), ffDim > 0, timeDim > 0, numVisualBlocks > 0,
              inVisualDim > 0, outVisualDim == inVisualDim, patchSize == [1, 2, 2],
              bakedLatentSize > 0, bakedLatentSize.isMultiple(of: 2), !bakedTimesteps.isEmpty,
              bakedVisualModulation, !visualCond, attentionType == "regular" else {
            throw KandinskyImageSRError.configuration("expected the baked BF16 ImageSR transformer.")
        }
    }

    package func timestepIndex(for timestep: Float) throws -> Int {
        guard let index = bakedTimesteps.firstIndex(where: { abs($0 - timestep) <= 1e-6 }) else {
            throw KandinskyImageSRError.configuration("timestep \(timestep) is absent from the baked checkpoint.")
        }
        return index
    }
}
