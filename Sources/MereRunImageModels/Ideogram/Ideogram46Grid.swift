import Foundation
import MLX

package struct Ideogram46Grid: Equatable {
    package let height: Int
    package let width: Int

    package init(height: Int, width: Int) {
        self.height = height
        self.width = width
    }

    package var count: Int { height * width }

    package static func positions(textCount: Int, references: [Self], output: Self) -> MLXArray {
        let text = (0..<textCount).map(Int32.init)
        var time = text
        var rows = text
        var columns = text

        func append(_ grid: Self, offset: Int) {
            for row in 0..<grid.height {
                for column in 0..<grid.width {
                    time.append(Int32(offset))
                    rows.append(Int32(offset + row))
                    columns.append(Int32(offset + column))
                }
            }
        }

        var offset = textCount
        for reference in references {
            append(reference, offset: offset)
            offset += max(reference.height, reference.width) + 1
        }
        append(output, offset: Ideogram4SampleBuilder.imagePositionOffset)
        return MLXArray(time + rows + columns).reshaped(3, 1, time.count)
    }
}

package struct Ideogram46Reference {
    package let grid: Ideogram46Grid
    package let tokens: MLXArray

    package init(mean: MLXArray) {
        let channels = Ideogram4SampleBuilder.latentChannels
        let patch = Ideogram4SampleBuilder.latentPatchSize
        let height = mean.dim(2)
        let width = mean.dim(3)
        let fine = mean.asType(.float32)
            .reshaped(1, channels, height / patch, patch, width / patch, patch)
            .transposed(0, 2, 4, 3, 5, 1)
            .reshaped(1, height / patch, width / patch, patch * patch * channels)
        let normalized = (fine - Ideogram4LatentNorm.shiftTensor(dtype: .float32))
            / Ideogram4LatentNorm.scaleTensor(dtype: .float32)

        let referencePatch = 4
        grid = Ideogram46Grid(height: height / referencePatch, width: width / referencePatch)
        tokens = normalized.reshaped(1, height / patch, width / patch, patch, patch, channels)
            .transposed(0, 5, 1, 3, 2, 4)
            .reshaped(1, channels, grid.height, referencePatch, grid.width, referencePatch)
            .transposed(0, 2, 4, 3, 5, 1)
            .reshaped(1, grid.count, referencePatch * referencePatch * channels)
    }
}
