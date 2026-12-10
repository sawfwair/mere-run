#if os(macOS)
// Adapted from ming-image-swift (MIT), Copyright (c) 2026 Xocialize.
// Pillow-exact 8-bit resampling (Pillow 12.3 libImaging/Resample.c + Convert.c), for the reference's
// image preprocessing — ViT input (bicubic, RGB), VAE reference image (torchvision→PIL bilinear, RGBA),
// Layer outputs (LANCZOS, RGBA). "Close" is not enough here: the fleet's Qwen2.5-VL port measured that
// CoreImage-vs-PIL bicubic differences (~6e-4) amplify through a ViT into flipped answers (qwen25vl-mlx-swift
// PILResize, E6). Gated byte-exact against PIL fixtures (Tests/MingImageTests/PILResampleTests).
//
// Faithful details:
//   filters: bilinear (support 1), bicubic a = −0.5 (support 2), lanczos-3 (support 3)
//   precompute_coeffs: scale = in/out; filterscale = max(scale, 1) (always antialiasing when downscaling);
//     center = (xx + 0.5)·scale; xmin = int(center − support + 0.5) clamped ≥ 0; xmax = int(center + support + 0.5)
//     clamped ≤ in; weights filter((x + xmin − center + 0.5)/filterscale), normalized to sum 1
//   8bpc fixed point: PRECISION_BITS = 22; coeffs rounded away from zero (±0.5); accumulators seeded with
//     1 << 21; clip8 = clamp(acc >> 22, 0, 255)
//   horizontal pass first, then vertical; a pass whose size is unchanged is skipped
//   RGBA (non-NEAREST): convert RGBA→RGBa (MULDIV255 premultiply), resample, RGBa→RGBA (255·c / a, truncating;
//     a ∈ {0, 255} copies)
import Foundation

public enum MingPIL {
    public enum Filter: Sendable {
        case bilinear, bicubic, lanczos
        var support: Double {
            switch self { case .bilinear: return 1; case .bicubic: return 2; case .lanczos: return 3 }
        }
        func weight(_ xIn: Double) -> Double {
            switch self {
            case .bilinear:
                let x = abs(xIn)
                return x < 1 ? 1 - x : 0
            case .bicubic:
                let a = -0.5, x = abs(xIn)
                if x < 1 { return ((a + 2) * x - (a + 3)) * x * x + 1 }
                if x < 2 { return (((x - 5) * x + 8) * x - 4) * a }
                return 0
            case .lanczos:
                guard -3.0 <= xIn && xIn < 3.0 else { return 0 }
                return sinc(xIn) * sinc(xIn / 3)
            }
        }
        private func sinc(_ xIn: Double) -> Double {
            if xIn == 0 { return 1 }
            let x = xIn * Double.pi
            return Foundation.sin(x) / x
        }
    }

    static let precisionBits = 32 - 8 - 2   // 22

    /// precompute_coeffs + normalize_coeffs_8bpc → per output index (xmin, count, integer coefficients).
    static func coefficients(inSize: Int, outSize: Int, filter: Filter) -> (bounds: [(Int, Int)], k: [[Int32]]) {
        let scale = Double(Float(inSize) - Float(0)) / Double(outSize)       // (double)(in1 − in0) / outSize
        let filterscale = max(scale, 1.0)
        let support = filter.support * filterscale
        let ss = 1.0 / filterscale
        var bounds: [(Int, Int)] = [], ks: [[Int32]] = []
        bounds.reserveCapacity(outSize); ks.reserveCapacity(outSize)
        let one = Double(1 << precisionBits)
        for xx in 0..<outSize {
            let center = (Double(xx) + 0.5) * scale
            var xmin = Int(center - support + 0.5); if xmin < 0 { xmin = 0 }
            var xmax = Int(center + support + 0.5); if xmax > inSize { xmax = inSize }
            xmax -= xmin
            var w = [Double](repeating: 0, count: max(xmax, 0))
            var ww = 0.0
            for x in 0..<max(xmax, 0) {
                let v = filter.weight((Double(x + xmin) - center + 0.5) * ss)
                w[x] = v; ww += v
            }
            var k = [Int32](repeating: 0, count: w.count)
            for x in 0..<w.count {
                let v = ww != 0 ? w[x] / ww : w[x]
                k[x] = v < 0 ? Int32(-0.5 + v * one) : Int32(0.5 + v * one)
            }
            bounds.append((xmin, max(xmax, 0))); ks.append(k)
        }
        return (bounds, ks)
    }

    @inline(__always) static func clip8(_ v: Int32) -> UInt8 {
        if v >= Int32((1 << precisionBits) << 8) { return 255 }
        if v <= 0 { return 0 }
        return UInt8(v >> Int32(precisionBits))
    }

    /// Image.resize on an 8-bit image of `channels` independent bands (modes L/RGB/RGBa semantics).
    public static func resampleBands(_ px: [UInt8], width: Int, height: Int, channels: Int,
                                     outWidth: Int, outHeight: Int, filter: Filter) -> [UInt8] {
        precondition(px.count == width * height * channels)
        if width == outWidth && height == outHeight { return px }
        let half = Int32(1 << (precisionBits - 1))
        var cur = px, curW = width
        if outWidth != width {                                  // horizontal pass
            let (b, k) = coefficients(inSize: width, outSize: outWidth, filter: filter)
            var out = [UInt8](repeating: 0, count: height * outWidth * channels)
            cur.withUnsafeBufferPointer { src in
                out.withUnsafeMutableBufferPointer { dst in
                    var acc = [Int32](repeating: 0, count: channels)
                    for y in 0..<height {
                        let rowIn = y * width * channels, rowOut = y * outWidth * channels
                        for xx in 0..<outWidth {
                            let (xmin, n) = b[xx], kk = k[xx]
                            for c in 0..<channels { acc[c] = half }
                            for x in 0..<n {
                                let p = rowIn + (xmin + x) * channels, w = kk[x]
                                for c in 0..<channels { acc[c] &+= Int32(src[p + c]) &* w }
                            }
                            for c in 0..<channels { dst[rowOut + xx * channels + c] = clip8(acc[c]) }
                        }
                    }
                }
            }
            cur = out; curW = outWidth
        }
        if outHeight != height {                                // vertical pass
            let (b, k) = coefficients(inSize: height, outSize: outHeight, filter: filter)
            var out = [UInt8](repeating: 0, count: outHeight * curW * channels)
            cur.withUnsafeBufferPointer { src in
                out.withUnsafeMutableBufferPointer { dst in
                    var acc = [Int32](repeating: 0, count: channels)
                    for yy in 0..<outHeight {
                        let (ymin, n) = b[yy], kk = k[yy]
                        for xx in 0..<curW {
                            for c in 0..<channels { acc[c] = half }
                            for y in 0..<n {
                                let p = ((ymin + y) * curW + xx) * channels, w = kk[y]
                                for c in 0..<channels { acc[c] &+= Int32(src[p + c]) &* w }
                            }
                            for c in 0..<channels { dst[(yy * curW + xx) * channels + c] = clip8(acc[c]) }
                        }
                    }
                }
            }
            cur = out
        }
        return cur
    }

    /// Convert.c rgba2rgbA: MULDIV255(c, a) = (t = c·a + 128, ((t >> 8) + t) >> 8).
    public static func premultiply(_ rgba: [UInt8]) -> [UInt8] {
        var out = rgba
        out.withUnsafeMutableBufferPointer { o in
            for i in stride(from: 0, to: o.count, by: 4) {
                let a = UInt32(o[i + 3])
                for c in 0..<3 { let t = UInt32(o[i + c]) * a + 128; o[i + c] = UInt8(((t >> 8) + t) >> 8) }
            }
        }
        return out
    }

    /// Convert.c rgbA2rgba: a ∈ {0, 255} copies; else CLIP8(255·c / a) (integer division).
    public static func unpremultiply(_ rgbA: [UInt8]) -> [UInt8] {
        var out = rgbA
        out.withUnsafeMutableBufferPointer { o in
            for i in stride(from: 0, to: o.count, by: 4) {
                let a = UInt32(o[i + 3])
                if a == 0 || a == 255 { continue }
                for c in 0..<3 { o[i + c] = UInt8(min(255, (255 * UInt32(o[i + c])) / a)) }
            }
        }
        return out
    }

    /// Image.resize for mode RGBA (non-NEAREST filters go through premultiplied RGBa, as Pillow does).
    public static func resizeRGBA(_ rgba: [UInt8], width: Int, height: Int, outWidth: Int, outHeight: Int,
                                  filter: Filter) -> [UInt8] {
        if width == outWidth && height == outHeight { return rgba }
        let r = resampleBands(premultiply(rgba), width: width, height: height, channels: 4,
                              outWidth: outWidth, outHeight: outHeight, filter: filter)
        return unpremultiply(r)
    }

    /// Image.convert("RGB") from RGBA: alpha is dropped, not composited.
    public static func dropAlpha(_ rgba: [UInt8]) -> [UInt8] {
        var out = [UInt8](repeating: 0, count: rgba.count / 4 * 3)
        for i in 0..<(rgba.count / 4) { out[3 * i] = rgba[4 * i]; out[3 * i + 1] = rgba[4 * i + 1]; out[3 * i + 2] = rgba[4 * i + 2] }
        return out
    }
}

#endif
