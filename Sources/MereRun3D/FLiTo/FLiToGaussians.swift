import Foundation
@preconcurrency import MLX

public enum FLiToSplatFormat: String, CaseIterable, Codable, Sendable {
    case ply
    case spz
    case both

    var filenames: [String] {
        switch self {
        case .ply: ["object.ply"]
        case .spz: ["object.spz"]
        case .both: ["object.ply", "object.spz"]
        }
    }
}

/// One cell expands to 64 Gaussians with 16 RGB spherical harmonic
/// coefficients each. Both encoders and the mesh color baker consume the
/// same Y-up prediction with +Z toward the viewer.
struct FLiToGaussians {
    static let perCell = 64

    let xyz: MLXArray
    let coefficients: MLXArray
    let opacityLogit: MLXArray
    let logScale: MLXArray
    let rotation: MLXArray

    init(cells: ArraySlice<FLiToCell>, shape: MLXArray, color: MLXArray) throws {
        let count = cells.count * Self.perCell
        guard shape.shape == [count, 10], color.shape == [count, 49] else {
            throw FLiToError.invalidOutput("Expected 10 shape and 49 color channels per Gaussian.")
        }
        let centers = MLXArray(cells.flatMap(\.center), [cells.count, 1, 3])
        let offsets = (sigmoid(shape[0..., 0..<3]) * 2 - 1) * 0.05
        let positions = (centers + offsets.reshaped(cells.count, Self.perCell, 3)).reshaped(count, 3)
        xyz = FLiToExportFrame.vectors(positions)
        let raw = shape[0..., 3..<7]
        let norm = sqrt(sum(raw * raw, axis: -1, keepDims: true))
        let radius = 0.01 * sigmoid(shape[0..., 7..<10])
        logScale = FLiToExportFrame.vectors(0.5 * log(radius * radius + 1e-6))
        rotation = FLiToExportFrame.quaternion(raw / norm)
        // Keep the unactivated logit, avoiding infinities from logit(sigmoid(x)).
        opacityLogit = color[0..., 0..<1] + 0.1
        coefficients = FLiToExportFrame.coefficients(color[0..., 1...].reshaped(count, 16, 3))
        let valid = MLX.isFinite(shape).all() .&& MLX.isFinite(color).all()
            .&& (norm .> 0).all() .&& MLX.isFinite(norm).all()
        guard valid.item(Bool.self) else {
            throw FLiToError.invalidOutput("Gaussian parameters are non-finite or have a zero rotation.")
        }
    }

    func plyRecords() -> MLXArray {
        let count = xyz.dim(0)
        let dc = coefficients[0..., 0]
        let rest = coefficients[0..., 1...].transposed(0, 2, 1).reshaped(count, 45)
        return MLX.concatenated([
            xyz, MLXArray.zeros([count, 3]), dc, rest, opacityLogit, logScale, rotation,
        ], axis: -1).asType(.float32)
    }

    static func plyHeader(count: Int) -> Data {
        var names = ["x", "y", "z", "nx", "ny", "nz"]
        names += (0..<3).map { "f_dc_\($0)" }
        names += (0..<45).map { "f_rest_\($0)" }
        names += ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
        let header = "ply\nformat binary_little_endian 1.0\nelement vertex \(count)\n"
            + "comment mere.run coordinate-system model-x-right-y-up-z-forward\n"
            + "comment mere.run mip-splatting\n"
            + names.map { "property float \($0)\n" }.joined() + "end_header\n"
        return Data(header.utf8)
    }

    /// Run the output heads in chunks so no second full copy of the PLY or
    /// the expanded shape/color tensors is needed during export.
    static func write(
        to directory: URL, format: FLiToSplatFormat, cells: [FLiToCell],
        onBatch: (Self) -> Void = { _ in },
        parameters: (Range<Int>) throws -> (shape: MLXArray, color: MLXArray)
    ) throws {
        let count = cells.count * perCell
        var file: FileHandle?
        defer { try? file?.close() }
        if format != .spz {
            let url = directory.appending(path: "object.ply")
            try plyHeader(count: count).write(to: url, options: .withoutOverwriting)
            file = try FileHandle(forWritingTo: url)
            try file?.seekToEnd()
        }
        var spz = format == .ply ? nil : FLiToSPZ(count: count)
        let chunk = 512
        for start in stride(from: 0, to: cells.count, by: chunk) {
            try Task.checkCancellation()
            let range = start..<min(start + chunk, cells.count)
            let (shape, color) = try parameters(range)
            let batch = try Self(cells: cells[range], shape: shape, color: color)
            onBatch(batch)
            if let file {
                let records = batch.plyRecords().asData(access: .noCopyIfContiguous)
                try file.write(contentsOf: records.data)
            }
            try spz?.append(batch)
        }
        try file?.synchronize()
        try spz?.write(to: directory.appending(path: "object.spz"))
    }
}
