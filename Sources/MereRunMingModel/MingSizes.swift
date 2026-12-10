#if os(macOS)
// Adapted from ming-image-swift (MIT), Copyright (c) 2026 Xocialize.
// Size resolution, mirroring the reference bit-for-bit (integer/IEEE-double arithmetic in the same order):
//   bailingmm_utils.process_ratio / get_closest_ratio / get_default_image_gen_hw   (diffusion buckets)
//   bailingmm_utils.smart_resize        (fetch_image: the first ViT resize — clamps each side ≥ factor)
//   image_processing_bailingmm2.smart_resize  (the image processor's second resize — raises if a side < factor)
//   infer.resolve_task_resolution       (per-task resolution buckets)
// Python's round() is half-to-even; int() truncates toward zero. Tables: SizeTables.swift (generated).
import Foundation

public enum MingTask: String, Sendable {
    case textToImage = "text-to-image"
    case imageEdit = "image-edit"
    case layerDecompose = "layer-decompose"

    /// infer.py TASK_RESOLUTION_BUCKETS / TASK_DEFAULT_RESOLUTIONS
    public var resolutionBuckets: [Int] {
        switch self {
        case .textToImage: return [1024, 2048]
        case .imageEdit: return [1024]
        case .layerDecompose: return [512, 1024]
        }
    }
    public var defaultResolution: Int {
        switch self {
        case .textToImage: return 2048
        case .imageEdit, .layerDecompose: return 1024
        }
    }
    /// Nearest supported bucket (ties → the smaller, as `min(key=(|v − r|, v))`).
    public func resolve(_ requested: Int?) -> Int {
        guard let r = requested else { return defaultResolution }
        return resolutionBuckets.min { (abs($0 - r), $0) < (abs($1 - r), $1) }!
    }
}

public struct MingSize: Equatable, Sendable, CustomStringConvertible {
    public let height: Int, width: Int
    public init(height: Int, width: Int) { self.height = height; self.width = width }
    public var description: String { "\(width)×\(height)" }
}

public enum MingSizes {
    static func pyRound(_ x: Double) -> Int { Int(x.rounded(.toNearestOrEven)) }

    /// get_closest_ratio: argmin over keys (insertion order) of |float(key) − h/w|.
    static func closest(height: Double, width: Double, table: [(key: String, h: Int, w: Int)]) -> (key: String, h: Int, w: Int) {
        let ar = height / width
        var best = table[0], bestD = abs(Double(table[0].key)! - ar)
        for row in table.dropFirst() {
            let d = abs(Double(row.key)! - ar)
            if d < bestD { best = row; bestD = d }
        }
        return best
    }

    /// process_ratio(ori_h, ori_w, highres) → (closest bucket, cover-fit resize of the original aspect).
    public static func processRatio(oriH: Int, oriW: Int, highres: Int = 512) -> (closest: MingSize, resize: MingSize) {
        let table = MingSizeTables.tables.min { abs($0.res - highres) < abs($1.res - highres) }!.rows
        let c = closest(height: Double(oriH), width: Double(oriW), table: table)
        let closestSize = MingSize(height: c.h, width: c.w)
        let resize: MingSize
        if Double(c.h) / Double(oriH) > Double(c.w) / Double(oriW) {
            resize = MingSize(height: c.h, width: Int(Double(oriW * c.h) / Double(oriH)))
        } else {
            resize = MingSize(height: Int(Double(oriH * c.w) / Double(oriW)), width: c.w)
        }
        return (closestSize, resize)
    }

    /// get_default_image_gen_hw(highres, aspect = w/h): process_ratio(512, int(512·aspect), highres).closest
    public static func defaultGenSize(highres: Int, aspect: Double? = nil) -> MingSize {
        processRatio(oriH: 512, oriW: Int(512.0 * (aspect ?? 1.0)), highres: highres).closest
    }

    /// bailingmm_utils.smart_resize (fetch_image): factor 28, pixels in [4·28², 1024·28²].
    public static func smartResizeFetch(height: Int, width: Int, factor: Int = 28,
                                        minPixels: Int = 4 * 28 * 28, maxPixels: Int = 1024 * 28 * 28) throws -> MingSize {
        guard Double(max(height, width)) / Double(min(height, width)) <= 200 else {
            throw MingError.config("absolute aspect ratio must be smaller than 200")
        }
        var hBar = max(factor, pyRound(Double(height) / Double(factor)) * factor)
        var wBar = max(factor, pyRound(Double(width) / Double(factor)) * factor)
        if hBar * wBar > maxPixels {
            let beta = (Double(height * width) / Double(maxPixels)).squareRoot()
            hBar = Int((Double(height) / beta / Double(factor)).rounded(.down)) * factor
            wBar = Int((Double(width) / beta / Double(factor)).rounded(.down)) * factor
        } else if hBar * wBar < minPixels {
            let beta = (Double(minPixels) / Double(height * width)).squareRoot()
            hBar = Int((Double(height) * beta / Double(factor)).rounded(.up)) * factor
            wBar = Int((Double(width) * beta / Double(factor)).rounded(.up)) * factor
        }
        return MingSize(height: hBar, width: wBar)
    }

    /// image_processing_bailingmm2.smart_resize (the processor's resize; preprocessor_config min = max = 451584).
    public static func smartResizeProcessor(height: Int, width: Int, factor: Int = 28,
                                            minPixels: Int = 451_584, maxPixels: Int = 451_584) throws -> MingSize {
        guard height >= factor, width >= factor else {
            throw MingError.config("height \(height) or width \(width) must be larger than factor \(factor)")
        }
        guard Double(max(height, width)) / Double(min(height, width)) <= 200 else {
            throw MingError.config("absolute aspect ratio must be smaller than 200")
        }
        var hBar = pyRound(Double(height) / Double(factor)) * factor
        var wBar = pyRound(Double(width) / Double(factor)) * factor
        if hBar * wBar > maxPixels {
            let beta = (Double(height * width) / Double(maxPixels)).squareRoot()
            hBar = Int((Double(height) / beta / Double(factor)).rounded(.down)) * factor
            wBar = Int((Double(width) / beta / Double(factor)).rounded(.down)) * factor
        } else if hBar * wBar < minPixels {
            let beta = (Double(minPixels) / Double(height * width)).squareRoot()
            hBar = Int((Double(height) * beta / Double(factor)).rounded(.up)) * factor
            wBar = Int((Double(width) * beta / Double(factor)).rounded(.up)) * factor
        }
        return MingSize(height: hBar, width: wBar)
    }
}

#endif
