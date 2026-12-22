import Foundation

/// Each group of four 16x16 patches contributes one language-model token.
package struct LFM3ImageGrid: Sendable, Equatable {
    package let width: Int
    package let height: Int
    package var tokens: Int { width / 32 * (height / 32) }

    package init(width: Int, height: Int) throws {
        let w = Double(width)
        let h = Double(height)
        guard min(width, height) > 0, max(w, h) / min(w, h) <= 200 else {
            throw LFM3Error("expected a nonempty image with aspect ratio at most 200:1")
        }
        let rounded = (w / 32).rounded(.toNearestOrEven) * (h / 32).rounded(.toNearestOrEven)
        func resized(_ side: Double) -> Int {
            switch rounded {
            case ..<64: Int(ceil(side * sqrt(65_536 / (w * h)) / 32)) * 32
            case 16_385...: max(1, Int(floor(side / sqrt(w * h / 16_777_216) / 32))) * 32
            default: Int((side / 32).rounded(.toNearestOrEven)) * 32
            }
        }
        self.width = resized(w)
        self.height = resized(h)
    }

    package static func validateProcessor(at url: URL) throws {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let image = try decoder.decode(Processor.self, from: Data(contentsOf: url)).imageProcessor
        guard image.imageProcessorType == "Lfm3VlImageProcessor",
              image.patchSize == 16, image.temporalPatchSize == 2, image.mergeSize == 2,
              image.size.shortestEdge == 65_536, image.size.longestEdge == 16_777_216,
              image.resample == 3, image.rescaleFactor == 1.0 / 255,
              image.doConvertRgb, image.doResize, image.doNormalize, image.doRescale,
              image.imageMean == [0.5, 0.5, 0.5], image.imageStd == image.imageMean else {
            throw LFM3Error("unsupported vision processor settings")
        }
    }

    private struct Processor: Decodable {
        let imageProcessor: Image
        struct Image: Decodable {
            struct Size: Decodable { let shortestEdge, longestEdge: Int }
            let size: Size
            let imageProcessorType: String
            let patchSize, temporalPatchSize, mergeSize, resample: Int
            let doConvertRgb, doResize, doNormalize, doRescale: Bool
            let imageMean, imageStd: [Double]
            let rescaleFactor: Double
        }
    }
}
