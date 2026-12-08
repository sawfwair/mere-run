import MLX

package struct KandinskyImageSRPipeline {
    private let transformer: KandinskyImageSRTransformer
    private let vae: AutoencoderKL
    private let tileSide: Int
    private let overlap: Double

    package init(transformer: KandinskyImageSRTransformer, vae: AutoencoderKL, tileSide: Int, overlap: Double) {
        self.transformer = transformer
        self.vae = vae
        self.tileSide = tileSide
        self.overlap = overlap
    }

    package func upscale(
        pixels: MLXArray,
        options: KandinskyImageSROptions,
        timestepIndex: Int,
        progress: (_ completed: Int, _ total: Int) -> Void
    ) throws -> [UInt8] {
        let sourceWidth = pixels.dim(3)
        let sourceHeight = pixels.dim(2)
        let width = sourceWidth * options.scale
        let height = sourceHeight * options.scale
        let tiles = KandinskyImageSRTiles(
            width: sourceWidth, height: sourceHeight, tileSize: tileSide, scale: options.scale, overlap: overlap
        )
        var output = KandinskyImageSRBlend(width: width, height: height)
        let total = tiles.rows.count * tiles.columns.count
        var completed = 0
        for (row, sourceTop) in tiles.rows.enumerated() {
            let wy = tiles.verticalWindow(row: row)
            for (column, sourceLeft) in tiles.columns.enumerated() {
                try Task.checkCancellation()
                let input = tiles.input(pixels, row: row, column: column)
                let pixels = predict(input, timestep: options.timestep, timestepIndex: timestepIndex)
                let top = sourceTop * options.scale
                let left = sourceLeft * options.scale
                let tileHeight = min(height - top, tileSide)
                let tileWidth = min(width - left, tileSide)
                let tile = pixels[0, 0..<tileHeight, 0..<tileWidth, 0...].asArray(Float.self)
                output.add(tile, top: top, left: left, width: tileWidth, height: tileHeight,
                    wx: tiles.horizontalWindow(column: column), wy: wy)
                completed += 1
                progress(completed, total)
                Memory.clearCache()
            }
        }
        return output.rgb
    }

    private func predict(_ input: MLXArray, timestep: Float, timestepIndex: Int) -> MLXArray {
        let configuration = vae.configuration
        let pixels = (input * 2 - 1).asType(.bfloat16)
        let mean = vae.encode(pixels)[0..., 0..<configuration.latentChannels, 0..., 0...]
        let latent = mean.asType(.float32) * configuration.scalingFactor
        eval(latent)

        let flow = transformer.predict(latent, timestepIndex: timestepIndex).asType(.float32)
        let corrected = latent - timestep * flow
        // This release applies the VAE scale without the FLUX latent shift.
        let unscaled = (corrected / configuration.scalingFactor).asType(.bfloat16)
        let decoded = vae.decodeUnscaledLatents(unscaled).asType(.float32)
        return ((clip(decoded, min: -1, max: 1) + 1) * 0.5).transposed(0, 2, 3, 1)
    }
}

struct KandinskyImageSRBlend {
    private let width: Int
    private var sums: [SIMD4<Float>]

    init(width: Int, height: Int) {
        self.width = width
        sums = Array(repeating: .zero, count: width * height)
    }

    mutating func add(
        _ tile: [Float], top: Int, left: Int, width tileWidth: Int, height tileHeight: Int,
        wx: [Float], wy: [Float]
    ) {
        for y in 0..<tileHeight {
            for x in 0..<tileWidth {
                let pixel = (y * tileWidth + x) * 3
                let weight = wy[y] * wx[x]
                sums[(top + y) * width + left + x] += SIMD4(
                    tile[pixel] * weight, tile[pixel + 1] * weight, tile[pixel + 2] * weight, weight
                )
            }
        }
    }

    var rgb: [UInt8] {
        var result = [UInt8]()
        result.reserveCapacity(sums.count * 3)
        for pixel in sums {
            let weight = max(1e-6, pixel.w)
            for channel in 0..<3 {
                result.append(UInt8(min(255, max(0, (pixel[channel] / weight) * 255))))
            }
        }
        return result
    }
}
