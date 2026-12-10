import AppKit
import ImageIO
import MereRunContract
import StudioKit
import SwiftUI

struct StudioLayerBoxEditor: View {
    @Environment(\.dismiss) private var dismiss
    let url: URL
    let initialBoxes: String
    let onApply: (String) -> Void

    @State private var image: NSImage?
    @State private var size: CGSize = .zero
    @State private var prompts: [StudioRegionPrompt] = []
    @State private var selection: UUID?

    private var boxes: [String] {
        prompts.compactMap { prompt in
            guard let rect = prompt.rect else { return nil }
            func normalize(_ value: CGFloat, extent: CGFloat) -> Int {
                min(999, max(0, Int((value / extent * 1000).rounded())))
            }
            let x1 = normalize(rect.minX, extent: size.width)
            let y1 = normalize(rect.minY, extent: size.height)
            let x2 = normalize(rect.maxX, extent: size.width)
            let y2 = normalize(rect.maxY, extent: size.height)
            guard x2 > x1, y2 > y1 else { return nil }
            let coordinates = [x1, y1, x2, y2].map(String.init).joined(separator: ",")
            return coordinates + (prompt.label.map { ",\($0)" } ?? "")
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("Draw layer boxes").font(.title2.bold())
            Text("Draw boxes around objects from front to back. Studio adds a final layer for the remaining background.")
                .foregroundStyle(MereRunTheme.textSecondary)
            if let image {
                Image(nsImage: image).resizable().scaledToFit().frame(maxHeight: 390)
                    .overlay {
                        GeometryReader { geometry in
                            StudioRegionPromptLayer(
                                prompts: $prompts, imageSize: size,
                                fitted: CGRect(origin: .zero, size: geometry.size),
                                tool: .constant(.box), selection: $selection,
                                maximumBoxes: ImageLayerPlan.maxBoxes
                            )
                        }
                    }
            } else {
                Text("The source image could not be loaded.")
            }
            HStack {
                Text("\(boxes.count) boxes").foregroundStyle(MereRunTheme.textSecondary)
                Button("Clear") { prompts = []; selection = nil }.disabled(prompts.isEmpty)
                Spacer()
                Button("Cancel") { dismiss() }.keyboardShortcut(.cancelAction)
                Button("Use boxes") {
                    onApply(boxes.joined(separator: "\n"))
                    dismiss()
                }
                .keyboardShortcut(.defaultAction)
                .disabled(image == nil)
            }
        }
        .padding(20)
        .frame(width: 570)
        .task { load() }
    }

    private func load() {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              let cg = CGImageSourceCreateImageAtIndex(source, 0, nil) else { return }
        size = CGSize(width: cg.width, height: cg.height)
        image = NSImage(cgImage: cg, size: size)
        prompts = initialBoxes.components(separatedBy: .newlines).compactMap { text in
            let fields = text.split(separator: ",", maxSplits: 4, omittingEmptySubsequences: false)
            let coordinates = fields.prefix(4).compactMap { Double($0.trimmingCharacters(in: .whitespaces)) }
            guard coordinates.count == 4, coordinates.allSatisfy((0...999).contains),
                  coordinates[0] < coordinates[2], coordinates[1] < coordinates[3] else { return nil }
            let rect = CGRect(
                x: size.width * coordinates[0] / 1000, y: size.height * coordinates[1] / 1000,
                width: size.width * (coordinates[2] - coordinates[0]) / 1000,
                height: size.height * (coordinates[3] - coordinates[1]) / 1000
            )
            return .box(rect, label: fields.count == 5 ? String(fields[4]) : nil)
        }
    }
}
