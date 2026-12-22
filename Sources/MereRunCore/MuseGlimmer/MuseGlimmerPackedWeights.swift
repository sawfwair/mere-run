import Foundation
import MereRunTensor
import MLX
import MLXNN

/// Meta's packed export uses three distinct layouts. Match every tensor to
/// the module's original shape before installing any packed replacements.
enum MuseGlimmerPackedWeights {
    static func index(at url: URL) throws -> HFSafetensorsIndex {
        let index = try JSONDecoder().decode(HFSafetensorsIndex.self, from: Data(contentsOf: url))
        guard !index.weightMap.isEmpty else { throw invalid(url.lastPathComponent) }
        for name in index.shardFilenames {
            guard name == (name as NSString).lastPathComponent, name.hasSuffix(".safetensors") else {
                throw invalid(name)
            }
        }
        return index
    }

    static func load(
        indexURL: URL,
        into model: Module,
        assistant: Bool = false,
        progress: (@Sendable (Int, Int) -> Void)? = nil
    ) throws {
        let index = try index(at: indexURL)
        let shards = index.shardFilenames
        let modules = Dictionary(uniqueKeysWithValues: model.namedModules())
        var expected = Dictionary(uniqueKeysWithValues: model.parameters().flattened().map { ($0.0, $0.1.shape) })
        // A module's metadata may precede or follow its codes in another shard.
        // Only keep those fragments until the last owning shard is loaded.
        let groups = Dictionary(grouping: index.weightMap.keys, by: { $0.split(separator: ".").dropLast().joined(separator: ".") })
        var ready: [String: [[String]]] = [:]
        for keys in groups.values {
            if let name = keys.compactMap({ index.weightMap[$0] }).max() {
                ready[name, default: []].append(keys)
            }
        }
        var fragments: [String: MLXArray] = [:]
        for (number, name) in shards.enumerated() {
            try Task.checkCancellation()
            let url = indexURL.deletingLastPathComponent().appending(path: name)
            let arrays = try MLX.loadArrays(url: url).filter { index.weightMap[$0.key] == name }
            MLX.eval(Array(arrays.values))
            fragments.merge(arrays) { _, new in new }
            var pending: [String: MLXArray] = [:]
            for keys in ready[name] ?? [] {
                for key in keys {
                    guard let value = fragments.removeValue(forKey: key) else { throw invalid(key) }
                    pending[key] = value
                }
            }
            var dense: [(String, MLXArray)] = []
            for key in pending.keys.sorted() where key.hasSuffix(".weight_scale") {
                let path = String(key.dropLast(".weight_scale".count))
                let destination = assistant && path == "fc" ? "encoder.fc" : path
                guard let shape = expected.removeValue(forKey: destination + ".weight"), shape.count == 2,
                      let scale = pending.removeValue(forKey: key), scale.dtype == .float16 else { throw invalid(key) }
                if path.hasPrefix("model.vision_tower.layers.") {
                    let weight = try vision(path: path, shape: shape, scale: scale, pending: &pending)
                    dense.append((destination + ".weight", weight))
                } else {
                    guard shape[1].isMultiple(of: 256), scale.shape == [shape[0], shape[1] / 256],
                          let offset = pending.removeValue(forKey: path + ".weight_offset"),
                          offset.dtype == .float16, offset.shape == scale.shape,
                          let packed = pending.removeValue(forKey: path + ".weight_packed"),
                          packed.dtype == .uint8, packed.shape == [shape[0], shape[1] / 2] else { throw invalid(path) }
                    let replacement: Module
                    if modules[destination] is Embedding {
                        replacement = FractionalQ4Embedding(packed: packed, scale: scale, offset: offset)
                    } else if modules[destination] is Linear {
                        replacement = FractionalQ4Linear(packed: packed, scale: scale, offset: offset)
                    } else { throw invalid(destination) }
                    let parts = destination.split(separator: ".")
                    let parentPath = parts.dropLast().joined(separator: ".")
                    guard let parent = parentPath.isEmpty ? model : modules[parentPath],
                          let leaf = parts.last else { throw invalid(destination) }
                    try parent.update(modules: ModuleChildren.unflattened([(String(leaf), replacement)]), verify: .noUnusedKeys)
                    MLX.eval(replacement.parameters())
                }
            }
            for (key, array) in pending {
                let destination = assistant ? MuseGlimmerDFlash2WeightKeys.normalized(key) : key
                if array.ndim == 2 && (key.hasPrefix("model.language_model.") || key == "lm_head.weight"
                    || key == "fc.weight" || (key.hasPrefix("layers.") && key.hasSuffix("_proj.weight"))) {
                    throw invalid(key)
                }
                guard array.dtype == .bfloat16, expected.removeValue(forKey: destination) == array.shape else { throw invalid(key) }
                dense.append((destination, array))
            }
            MLX.eval(dense.map(\.1))
            try model.update(parameters: ModuleParameters.unflattened(dense), verify: .noUnusedKeys)
            progress?(number + 1, shards.count)
        }
        if let missing = expected.keys.sorted().first { throw invalid(missing) }
    }

    static func vision(path: String, shape: [Int], scale: MLXArray, pending: inout [String: MLXArray]) throws -> MLXArray {
        guard shape[1].isMultiple(of: 32), scale.shape == [shape[0], shape[1] / 32] else { throw invalid(path) }
        let factor = scale.asType(.float32).reshaped(-1, 1)
        let result: MLXArray
        if !path.hasSuffix(".attn.v_proj"), !path.hasSuffix(".mlp.fc2") {
            guard let packed = pending.removeValue(forKey: path + ".weight_packed"), packed.dtype == .uint8, packed.shape == [shape[0], shape[1] / 2],
                  let minimum = pending.removeValue(forKey: path + ".weight_min"),
                  minimum.dtype == .float16, minimum.shape == scale.shape else { throw invalid(path) }
            result = FractionalQ4.unpack(packed).reshaped(-1, 32) * factor + minimum.asType(.float32).reshaped(-1, 1)
        } else {
            guard let signed = pending.removeValue(forKey: path + ".weight"),
                  signed.dtype == .int8, signed.shape == shape else { throw invalid(path) }
            result = signed.asType(.float32).reshaped(-1, 32) * factor
        }
        return result.reshaped(shape).asType(.bfloat16)
    }

    private static func invalid(_ key: String) -> MuseGlimmerError {
        .unsupportedConfiguration("Missing or incompatible tensor in packed Muse Glimmer checkpoint: \(key)")
    }
}
