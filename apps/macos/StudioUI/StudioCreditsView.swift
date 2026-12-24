import AppKit
import StudioKit
import SwiftUI

package struct StudioCreditsView: View {
    package static let windowID = "credits"
    package static let title = "Credits"

    package init() {}

    package var body: some View {
        VStack(alignment: .leading, spacing: MereRunTheme.Spacing.lg) {
            Text("mere.run")
                .font(MereRunTheme.Brand.font())
                .foregroundStyle(MereRunTheme.textPrimary)

            Grid(alignment: .leading, horizontalSpacing: MereRunTheme.Spacing.xxl, verticalSpacing: MereRunTheme.Spacing.md) {
                creditRow("Local inference") {
                    Link("MLX", destination: URL(string: "https://github.com/ml-explore/mlx")!)
                    Link("MLX Swift", destination: URL(string: "https://github.com/ml-explore/mlx-swift")!)
                    Link("llama.cpp", destination: URL(string: "https://github.com/ggml-org/llama.cpp")!)
                }
                creditRow("Music generation") {
                    Link("ACE Music", destination: StudioProductBoundary.aceMusicURL)
                }
                creditRow("App updates") {
                    Link("Sparkle", destination: URL(string: "https://github.com/sparkle-project/Sparkle")!)
                }
                creditRow("Typefaces") {
                    Link("Caveat", destination: URL(string: "https://github.com/googlefonts/caveat")!)
                    Link("Instrument Serif", destination: URL(string: "https://github.com/Instrument/instrument-serif")!)
                }
            }

            Divider()
            if let notices = Bundle.main.url(
                forResource: "THIRD_PARTY_NOTICES", withExtension: "md", subdirectory: "ThirdPartyLicenses"
            ) {
                Button("Show third-party notices in Finder") {
                    NSWorkspace.shared.activateFileViewerSelecting([notices])
                }
                .buttonStyle(.link)
            } else {
                Link("Third-party notices", destination: URL(string: "https://github.com/sawfwair/mere-run/blob/main/THIRD_PARTY_NOTICES.md")!)
            }
        }
        .font(MereRunTheme.bodyFont)
        .foregroundStyle(MereRunTheme.accent)
        .padding(MereRunTheme.Spacing.xxl)
        .fixedSize()
        .background(MereRunTheme.background)
    }

    private func creditRow(_ role: String, @ViewBuilder links: () -> some View) -> some View {
        GridRow {
            Text(role).foregroundStyle(MereRunTheme.textSecondary)
            HStack(spacing: MereRunTheme.Spacing.md, content: links)
        }
    }
}
