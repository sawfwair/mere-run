import Accelerate
import CoreGraphics
import Foundation

extension StudioLayerComposition {
    /// Writes a Photoshop PSD v1 document with 8-bit sRGB pixel layers and a merged preview.
    /// https://www.adobe.com/devnet-apps/photoshop/fileformatashtml/
    func psdData() throws -> Data {
        let width = Int(pixels.width)
        let height = Int(pixels.height)
        guard (1...30_000).contains(width), (1...30_000).contains(height),
              let count = Int16(exactly: layers.count), count > 0 else { throw ExportFailure.psdLimits }
        guard let space = CGColorSpace(name: CGColorSpace.sRGB) else { throw ExportFailure.render }

        let planeSize = width * height
        let channelLength = planeSize + 2  // Each layer channel starts with its compression field.
        var records = Data()
        for layer in layers {
            try records.appendLayerRecord(layer, width: width, height: height, channelLength: channelLength)
        }
        let layerInfoLength = 2 + records.count + layers.count * 4 * channelLength
        let paddedLength = layerInfoLength + (layerInfoLength % 2)
        let resources = psdColorProfile(space)
        let fileSize = 26 + 4 + 4 + resources.count + 12 + paddedLength + 2 + 4 * planeSize
        guard fileSize <= Int(Int32.max) else { throw ExportFailure.psdLimits }

        var file = Data(capacity: fileSize)
        file.append(contentsOf: "8BPS".utf8)
        file.appendBigEndian(UInt16(1))   // PSD version
        file.append(Data(count: 6))
        file.appendBigEndian(UInt16(4))   // RGBA
        file.appendBigEndian(UInt32(height))
        file.appendBigEndian(UInt32(width))
        file.appendBigEndian(UInt16(8))   // Bits per channel
        file.appendBigEndian(UInt16(3))   // RGB color mode
        file.appendBigEndian(UInt32(0))   // No color mode data
        file.appendBigEndian(UInt32(resources.count))
        file.append(resources)

        file.appendBigEndian(UInt32(paddedLength + 8))  // Layer and mask information
        file.appendBigEndian(UInt32(paddedLength))
        file.appendBigEndian(-count)      // The merged alpha channel is transparency.
        file.append(records)
        for layer in layers {
            guard let image = layer.raster.bitmap.cgImage, image.width == width, image.height == height else {
                throw ExportFailure.readLayer
            }
            let channels = try psdPlanes(from: image, space: space, whiteMatte: false)
            for channel in 0..<4 {
                file.appendBigEndian(UInt16(0))  // Raw layer channel
                file.append(channels[(channel * planeSize)..<((channel + 1) * planeSize)])
            }
        }
        if layerInfoLength != paddedLength { file.append(0) }
        file.appendBigEndian(UInt32(0))   // No global layer mask
        file.appendBigEndian(UInt16(0))   // Raw merged image
        file.append(try psdPlanes(from: compositeImage(), space: space, whiteMatte: true))
        return file
    }

    private func psdColorProfile(_ space: CGColorSpace) -> Data {
        guard let profile = space.copyICCData() as Data? else { return Data() }
        var resource = Data("8BIM".utf8)
        resource.appendBigEndian(UInt16(1039))  // ICC profile
        resource.appendBigEndian(UInt16(0))     // Empty resource name with padding
        resource.appendBigEndian(UInt32(profile.count))
        resource.append(profile)
        if profile.count % 2 != 0 { resource.append(0) }
        return resource
    }

    private func psdPlanes(from image: CGImage, space: CGColorSpace, whiteMatte: Bool) throws -> Data {
        let alphaInfo: CGImageAlphaInfo = whiteMatte ? .premultipliedLast : .last
        guard let format = vImage_CGImageFormat(
            bitsPerComponent: 8, bitsPerPixel: 32, colorSpace: space,
            bitmapInfo: CGBitmapInfo(rawValue: alphaInfo.rawValue), renderingIntent: .defaultIntent
        ) else { throw ExportFailure.render }
        var rgba = try vImage_Buffer(cgImage: image, format: format)
        defer { rgba.free() }

        let planeSize = image.width * image.height
        var channels = Data(count: 4 * planeSize)
        let status = channels.withUnsafeMutableBytes { (bytes: UnsafeMutableRawBufferPointer) in
            func plane(_ index: Int) -> vImage_Buffer {
                vImage_Buffer(data: bytes.baseAddress! + index * planeSize,
                              height: rgba.height, width: rgba.width, rowBytes: image.width)
            }
            var red = plane(0), green = plane(1), blue = plane(2), alpha = plane(3)
            // The vImage conversion splits the four bytes in storage order.
            return vImageConvert_ARGB8888toPlanar8(&rgba, &red, &green, &blue, &alpha, vImage_Flags(kvImageNoFlags))
        }
        guard status == kvImageNoError else { throw ExportFailure.render }

        if whiteMatte {
            // Photoshop stores the merged RGB over white alongside the original alpha.
            channels.withUnsafeMutableBytes { (bytes: UnsafeMutableRawBufferPointer) in
                for index in 0..<planeSize {
                    let white = 255 - bytes[3 * planeSize + index]
                    bytes[index] += white
                    bytes[planeSize + index] += white
                    bytes[2 * planeSize + index] += white
                }
            }
        }
        return channels
    }
}

private extension Data {
    mutating func appendLayerRecord(
        _ layer: StudioLayerComposition.Layer, width: Int, height: Int, channelLength: Int
    ) throws {
        guard let top = Int32(exactly: layer.offset.y), let left = Int32(exactly: layer.offset.x),
              let bottom = Int32(exactly: Int64(top) + Int64(height)),
              let right = Int32(exactly: Int64(left) + Int64(width)) else { throw StudioLayerComposition.ExportFailure.psdLimits }
        appendBigEndian(top)
        appendBigEndian(left)
        appendBigEndian(bottom)
        appendBigEndian(right)
        let channelIDs: [Int16] = [0, 1, 2, -1]  // Red, green, blue, transparency
        appendBigEndian(UInt16(channelIDs.count))
        for id in channelIDs {
            appendBigEndian(id)
            appendBigEndian(UInt32(channelLength))
        }
        append(contentsOf: "8BIMnorm".utf8)
        append(contentsOf: [255, 0, layer.isVisible ? 0 : 2, 0])  // Opacity, clipping, flags, padding

        let name = layer.name.utf8.prefix(255)  // Studio's layer names are ASCII.
        let namePadding = (4 - (name.count + 1) % 4) % 4
        appendBigEndian(UInt32(8 + 1 + name.count + namePadding))
        appendBigEndian(UInt32(0))  // No layer mask
        appendBigEndian(UInt32(0))  // No blending ranges
        append(UInt8(name.count))
        append(contentsOf: name)
        append(Data(count: namePadding))
    }

    mutating func appendBigEndian<T: FixedWidthInteger>(_ value: T) {
        var bigEndian = value.bigEndian
        Swift.withUnsafeBytes(of: &bigEndian) { append(contentsOf: $0) }
    }
}
