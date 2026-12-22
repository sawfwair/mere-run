import Foundation
import MLX

public enum ACEMusicError: LocalizedError {
    case invalidCheckpoint(String)
    case invalidRequest(String)
    case generationFailed(String)
    case paused

    public var errorDescription: String? {
        switch self {
        case .paused: return "ACE Music session paused."
        case .invalidCheckpoint(let message), .invalidRequest(let message), .generationFailed(let message):
            return "ACE Music: \(message)"
        }
    }
}

struct ACEMusicWeights {
    private(set) var arrays: [String: MLXArray]

    mutating func take(_ name: String, _ shape: [Int], dtype: DType) throws -> MLXArray {
        guard let array = arrays.removeValue(forKey: name), array.shape == shape, array.dtype == dtype else {
            throw ACEMusicError.invalidCheckpoint("Expected \(name) with shape \(shape) and dtype \(dtype).")
        }
        return array
    }

    mutating func extract(_ prefix: String) -> [String: MLXArray] {
        let keys = arrays.keys.filter { $0.hasPrefix(prefix) }
        let values = keys.compactMap { key in
            arrays.removeValue(forKey: key).map { (String(key.dropFirst(prefix.count)), $0) }
        }
        return Dictionary(uniqueKeysWithValues: values)
    }

    func finish() throws {
        guard arrays.isEmpty else {
            throw ACEMusicError.invalidCheckpoint("Unexpected tensors: \(arrays.keys.sorted().prefix(5).joined(separator: ", ")).")
        }
    }
}

struct ACEMusicLinear {
    let weight: MLXArray
    let bias: MLXArray

    init(_ weights: inout ACEMusicWeights, _ name: String, input: Int, output: Int, dtype: DType, computeDType: DType? = nil) throws {
        weight = try weights.take(name + ".weight", [output, input], dtype: dtype).asType(computeDType ?? dtype)
        bias = try weights.take(name + ".bias", [output], dtype: dtype).asType(computeDType ?? dtype)
        eval(weight, bias)
    }

    func callAsFunction(_ input: MLXArray) -> MLXArray {
        addMM(bias, input, weight.T)
    }
}
