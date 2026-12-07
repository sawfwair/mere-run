import Foundation
#if canImport(FoundationXML)
import FoundationXML
#endif

package enum UnlimitedSVGDocument {
    /// Match root tags while allowing nested SVG elements, comments and CDATA in the output.
    package static func extract(from generated: String) throws -> String {
        let tags = #/(?s)<!--.*?-->|<!\[CDATA\[.*?\]\]>|<\?.*?\?>|</?svg(?=[\s/>])(?:"[^"]*"|'[^']*'|[^"'<>])*>/#
        var start: String.Index?
        var depth = 0
        for match in generated.matches(of: tags) {
            let tag = generated[match.range]
            if tag.hasPrefix("</svg") {
                guard depth > 0 else { continue }
                depth -= 1
            } else if tag.hasPrefix("<svg") {
                if start == nil { start = match.range.lowerBound }
                if !tag.hasSuffix("/>") { depth += 1 }
            } else {
                continue
            }

            if let start, depth == 0 {
                let svg = String(generated[start..<match.range.upperBound])
                let parser = XMLParser(data: Data(svg.utf8))
                parser.shouldProcessNamespaces = true
                parser.shouldResolveExternalEntities = false
                guard parser.parse() else { throw UnlimitedSVGError.invalidDocument }
                return svg
            }
        }
        throw UnlimitedSVGError.incompleteDocument
    }
}

package enum UnlimitedSVGError: LocalizedError {
    case invalidOptions
    case invalidTokenizer
    case missingFiles([String])
    case incompleteDocument
    case invalidDocument

    package var errorDescription: String? {
        switch self {
        case .invalidOptions: "Unlimited-SVG requires 1–30000 output tokens and a finite temperature between 0 and 2."
        case .invalidTokenizer: "The Unlimited-SVG tokenizer does not match the released checkpoint."
        case .missingFiles(let files): "Missing Unlimited-SVG files: \(files.joined(separator: ", "))."
        case .incompleteDocument: "Unlimited-SVG did not generate a complete <svg> element. Try a larger --max-tokens budget."
        case .invalidDocument: "Unlimited-SVG generated malformed SVG XML."
        }
    }
}
