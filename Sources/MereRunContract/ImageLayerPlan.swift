import Foundation

/// Ming's front-to-back layer specification, shared by the CLI and Studio.
package struct ImageLayerPlan: Equatable, Sendable {
    package static let defaultCount = 4
    package static let maxCount = 12
    package static let maxBoxes = maxCount - 1
    package let prompt: String
    package let count: Int

    package init(specification: String?, count: Int? = nil, boxes: [String] = []) throws {
        let spec = specification?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        guard boxes.isEmpty || spec.isEmpty else {
            throw Issue("Provide a layer plan or bounding boxes.")
        }

        let descriptions = try boxes.map(Self.boxDescription)
        let stated = Self.statedCount(in: spec)
        let layerList = spec.replacingOccurrences(
            of: #",[ \t]*(?=layer\s+\d+\s*:)"#, with: "\n", options: [.regularExpression, .caseInsensitive]
        )
        let inferred = descriptions.isEmpty ? stated ?? Self.listCount(in: layerList) : descriptions.count + 1
        if let count, let inferred, count != inferred {
            throw Issue("The layer count \(count) conflicts with the plan's \(inferred) layers.")
        }
        let resolved = count ?? inferred ?? Self.defaultCount
        guard (1...Self.maxCount).contains(resolved) else {
            throw Issue("Choose between 1 and \(Self.maxCount) layers.")
        }

        self.count = resolved
        let header = "Decompose this image into \(resolved) layers"
        if !descriptions.isEmpty {
            let rows = (descriptions + ["The remaining background."]).enumerated().map { "Layer \($0.offset + 1): \($0.element)" }
            self.prompt = Self.formattedPlan(header, count: resolved, body: rows.joined(separator: "\n"))
        } else if stated != nil {
            self.prompt = spec
        } else if spec.isEmpty {
            self.prompt = header + "."
        } else {
            self.prompt = Self.formattedPlan(header, count: resolved, body: layerList)
        }
    }

    private static func formattedPlan(_ header: String, count: Int, body: String) -> String {
        "\(header) with the following specifications:\n\nNumber of layers: \(count)\n\(body)"
    }

    private static func statedCount(in text: String) -> Int? {
        let lower = text.lowercased()
        if let match = lower.range(of: #"decompose this image into\s+\d+\s+layers?"#, options: .regularExpression) {
            return lower[match].split(whereSeparator: { !$0.isNumber }).first.flatMap { Int($0) }
        }
        for line in text.components(separatedBy: .newlines) {
            let clean = line.trimmingCharacters(in: .whitespaces).lowercased()
            let prefix = "number of layers:"
            if clean.hasPrefix(prefix), let count = Int(clean.dropFirst(prefix.count).trimmingCharacters(in: .whitespaces)) {
                return count
            }
        }
        return nil
    }

    private static func listCount(in text: String) -> Int? {
        let indices = text.components(separatedBy: .newlines).compactMap { line -> Int? in
            let clean = line.trimmingCharacters(in: .whitespaces).lowercased()
            guard let range = clean.range(of: #"^layer\s+\d+\s*:"#, options: .regularExpression) else { return nil }
            return clean[range].split(whereSeparator: { !$0.isNumber }).first.flatMap { Int($0) }
        }
        return indices.max()
    }

    private static func boxDescription(_ text: String) throws -> String {
        let fields = text.split(separator: ",", maxSplits: 4, omittingEmptySubsequences: false)
        let values = fields.prefix(4).compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }
        guard values.count == 4, values.allSatisfy((0...999).contains), values[0] < values[2], values[1] < values[3] else {
            throw Issue("Use x1,y1,x2,y2[,label] with increasing coordinates from 0 through 999.")
        }
        let coordinates = values.map(String.init).joined(separator: ", ")
        let target = fields.count == 5 ? fields[4].trimmingCharacters(in: .whitespaces) : ""
        let box = "The foreground element at bbox [\(coordinates)] (normalized 0-999 coordinates on a 1000x1000 scale, xyxy)"
        return target.isEmpty ? box + "." : box + "; target: \(target)."
    }

    package struct Issue: LocalizedError {
        package let message: String

        init(_ message: String) { self.message = message }

        package var errorDescription: String? { message }
    }
}
