import AppKit
@testable import StudioKit
@testable import StudioUI
import SwiftUI
import XCTest

@MainActor
final class MereRunThemeTests: XCTestCase {
    func testNSColorHexParsesSRGBComponents() throws {
        let color = try XCTUnwrap(NSColor(hex: "C9A65D").usingColorSpace(.sRGB))
        XCTAssertEqual(color.redComponent, CGFloat(0xC9) / 255, accuracy: 0.001)
        XCTAssertEqual(color.greenComponent, CGFloat(0xA6) / 255, accuracy: 0.001)
        XCTAssertEqual(color.blueComponent, CGFloat(0x5D) / 255, accuracy: 0.001)
    }

    func testDynamicNSColorResolvesPerAppearance() throws {
        // The exact mechanism the theme uses: a name-less dynamic provider keyed on darkAqua.
        let dynamic = NSColor(name: nil) { appearance in
            appearance.bestMatch(from: [.aqua, .darkAqua]) == .darkAqua
                ? NSColor(hex: "000000")
                : NSColor(hex: "FFFFFF")
        }
        let light = try XCTUnwrap(NSAppearance(named: .aqua))
        let dark = try XCTUnwrap(NSAppearance(named: .darkAqua))

        var lightValue: CGFloat = -1
        var darkValue: CGFloat = -1
        light.performAsCurrentDrawingAppearance {
            lightValue = dynamic.usingColorSpace(.sRGB)?.redComponent ?? -1
        }
        dark.performAsCurrentDrawingAppearance {
            darkValue = dynamic.usingColorSpace(.sRGB)?.redComponent ?? -1
        }

        XCTAssertEqual(lightValue, 1.0, accuracy: 0.01, "light resolves to white")
        XCTAssertEqual(darkValue, 0.0, accuracy: 0.01, "dark resolves to black")
    }

    /// Studio, the docs, and mere.run share one palette. This reads the shared file itself, so it
    /// also catches a `NouveauTokens.swift` that was edited by hand or never regenerated.
    func testThemeUsesTheSharedNouveauColors() throws {
        let shared = try sharedTokens()
        let mapping: [(name: String, color: Color)] = [
            ("paper", MereRunTheme.background), ("sheet", MereRunTheme.surface),
            ("raised", MereRunTheme.surfaceRaised), ("line", MereRunTheme.border),
            ("ink", MereRunTheme.textPrimary), ("soft", MereRunTheme.textSecondary),
            ("faint", MereRunTheme.textMuted), ("accent", MereRunTheme.accent),
            ("on-accent", MereRunTheme.onAccent), ("warning", MereRunTheme.yellow),
            ("danger", MereRunTheme.red)
        ]
        for (name, color) in mapping {
            let token = try XCTUnwrap(shared.color[name], name)
            XCTAssertEqual(try hex(color, .aqua), token.light, "\(name), light")
            XCTAssertEqual(try hex(color, .darkAqua), token.dark, "\(name), dark")
        }
        XCTAssertEqual(shared.font["mark"]?.family, MereRunTheme.Brand.familyName)
        XCTAssertEqual(shared.font["display"]?.family, Nouveau.displayFamily)
    }

    func testTextMeetsContrastOnEveryFill() throws {
        let text = [MereRunTheme.textPrimary, MereRunTheme.textSecondary, MereRunTheme.textMuted, MereRunTheme.accent]
        let fills = [MereRunTheme.background, MereRunTheme.surface, MereRunTheme.surfaceRaised, MereRunTheme.accentSoft]
        let onFill = [(MereRunTheme.onAccent, MereRunTheme.accent), (MereRunTheme.onAccent, MereRunTheme.red)]
        for appearance in [NSAppearance.Name.aqua, .darkAqua] {
            for (foreground, fill) in text.flatMap({ color in fills.map { (color, $0) } }) + onFill {
                let levels = try [luminance(foreground, appearance), luminance(fill, appearance)].sorted()
                let pair = try "\(hex(foreground, appearance)) on \(hex(fill, appearance))"
                XCTAssertGreaterThanOrEqual((levels[1] + 0.05) / (levels[0] + 0.05), 4.5, pair)
            }
        }
    }

    private struct SharedTokens: Decodable {
        struct Shade: Decodable { let light, dark: String }
        struct Face: Decodable { let family: String }
        let color: [String: Shade]
        let font: [String: Face]
    }

    private func sharedTokens() throws -> SharedTokens {
        let repository = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let file = repository.appendingPathComponent("design/nouveau/tokens.json")
        return try JSONDecoder().decode(SharedTokens.self, from: Data(contentsOf: file))
    }

    private func components(_ color: Color, _ appearance: NSAppearance.Name) throws -> [CGFloat] {
        var resolved: NSColor?
        try XCTUnwrap(NSAppearance(named: appearance)).performAsCurrentDrawingAppearance {
            resolved = NSColor(color).usingColorSpace(.sRGB)
        }
        let color = try XCTUnwrap(resolved)
        return [color.redComponent, color.greenComponent, color.blueComponent]
    }

    private func hex(_ color: Color, _ appearance: NSAppearance.Name) throws -> String {
        try "#" + components(color, appearance).map { String(format: "%02x", Int(($0 * 255).rounded())) }.joined()
    }

    private func luminance(_ color: Color, _ appearance: NSAppearance.Name) throws -> CGFloat {
        let linear = try components(color, appearance).map { $0 <= 0.04045 ? $0 / 12.92 : pow(($0 + 0.055) / 1.055, 2.4) }
        return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]
    }
}
