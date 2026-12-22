import AppKit
import AVFoundation
import StudioKit
import SwiftUI

struct StudioLayerRaster {
    let bitmap: NSBitmapImageRep
    let image: NSImage

    init?(_ url: URL) {
        guard let data = try? Data(contentsOf: url), let bitmap = NSBitmapImageRep(data: data) else { return nil }
        self.bitmap = bitmap
        self.image = NSImage(size: bitmap.size)
        image.addRepresentation(bitmap)
    }

    func isVisible(at point: CGPoint, in frame: CGRect) -> Bool {
        guard !frame.isEmpty, frame.contains(point) else { return false }
        let x = Int((point.x - frame.minX) / frame.width * CGFloat(bitmap.pixelsWide))
        let y = Int((point.y - frame.minY) / frame.height * CGFloat(bitmap.pixelsHigh))
        return (bitmap.colorAt(x: x, y: y)?.alphaComponent ?? 0) > 0.08
    }
}

struct StudioLayerComposition {
    struct Layer: Identifiable {
        let id: URL
        let name: String
        let raster: StudioLayerRaster
        let offset: StudioLayerOffset
        var isVisible = true
    }

    let pixels: CGSize
    /// Back to front, in the same order as the layer canvas.
    let layers: [Layer]

    func pngData() throws -> Data {
        guard let data = NSBitmapImageRep(cgImage: try compositeImage()).representation(using: .png, properties: [:]) else {
            throw ExportFailure.render
        }
        return data
    }

    func compositeImage() throws -> CGImage {
        guard let space = CGColorSpace(name: CGColorSpace.sRGB), let context = CGContext(
            data: nil, width: Int(pixels.width), height: Int(pixels.height), bitsPerComponent: 8,
            bytesPerRow: 0, space: space, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else { throw ExportFailure.render }

        let artboard = CGRect(origin: .zero, size: pixels)
        context.clear(artboard)
        for layer in layers where layer.isVisible {
            guard let image = layer.raster.bitmap.cgImage else { throw ExportFailure.readLayer }
            // Studio measures offsets from the top left. Core Graphics measures from the bottom left.
            context.draw(image, in: artboard.offsetBy(dx: CGFloat(layer.offset.x), dy: -CGFloat(layer.offset.y)))
        }
        guard let image = context.makeImage() else { throw ExportFailure.render }
        return image
    }

    enum ExportFailure: LocalizedError {
        case readLayer, render, psdLimits

        var errorDescription: String? {
            switch self {
            case .readLayer: return "Studio couldn't read one of the layers."
            case .render: return "Studio couldn't render the layer stack."
            case .psdLimits: return "The layer stack exceeds the PSD format limits."
            }
        }
    }
}

/// An uncropped editing plane around a fixed artboard. Model PNGs share the artboard's dimensions.
struct StudioLayerCanvas: View {
    let pixels: CGSize
    /// Back to front, so the last hit is the first visible layer under the pointer.
    let layers: [StudioLayerComposition.Layer]
    @Binding var selection: URL?
    let onMove: (URL, StudioLayerOffset) -> Void

    private struct Move {
        let layer: StudioLayerComposition.Layer
        var translation: CGSize
    }

    @State private var moving: Move?

    var body: some View {
        GeometryReader { geometry in
            let bounds = CGRect(origin: .zero, size: geometry.size)
            let gutter = min(54, bounds.width * 0.12, bounds.height * 0.14)
            let board = AVMakeRect(aspectRatio: pixels, insideRect: bounds.insetBy(dx: gutter, dy: gutter))
            ZStack(alignment: .topLeading) {
                MereRunTheme.surfaceRaised.opacity(0.45)
                StudioTransparencyGrid()
                    .frame(width: board.width, height: board.height)
                    .position(x: board.midX, y: board.midY)
                ForEach(layers) { layer in
                    let frame = frame(for: layer, board: board)
                    Image(nsImage: layer.raster.image)
                        .resizable()
                        .frame(width: frame.width, height: frame.height)
                        .position(x: frame.midX, y: frame.midY)
                        .accessibilityHidden(true)
                }
                Rectangle()
                    .strokeBorder(MereRunTheme.textSecondary.opacity(0.55), style: StrokeStyle(lineWidth: 1, dash: [4, 3]))
                    .frame(width: board.width, height: board.height)
                    .position(x: board.midX, y: board.midY)
                    .allowsHitTesting(false)
            }
            .clipped()
            .contentShape(Rectangle())
            .gesture(DragGesture(minimumDistance: 0)
                .onChanged { change in
                    if moving == nil,
                       let layer = layers.last(where: { layer in
                           layer.raster.isVisible(at: change.startLocation, in: frame(for: layer, board: board))
                       }) {
                        selection = layer.id
                        moving = Move(layer: layer, translation: .zero)
                    }
                    moving?.translation = change.translation
                }
                .onEnded { change in
                    guard let moving else { return }
                    self.moving = nil
                    guard board.width > 0, board.height > 0 else { return }
                    onMove(moving.layer.id, .init(
                        x: moving.layer.offset.x + Int((change.translation.width * pixels.width / board.width).rounded()),
                        y: moving.layer.offset.y + Int((change.translation.height * pixels.height / board.height).rounded())
                    ))
                })
        }
        .accessibilityLabel("Layer canvas")
        .accessibilityHint("Select a layer in the list to edit its position.")
    }

    private func frame(for layer: StudioLayerComposition.Layer, board: CGRect) -> CGRect {
        let delta = moving?.layer.id == layer.id ? moving?.translation ?? .zero : .zero
        return board.offsetBy(
            dx: CGFloat(layer.offset.x) * board.width / pixels.width + delta.width,
            dy: CGFloat(layer.offset.y) * board.height / pixels.height + delta.height
        )
    }
}
