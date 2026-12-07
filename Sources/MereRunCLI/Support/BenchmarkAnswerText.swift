import Foundation

enum BenchmarkAnswerText {
    static func candidates(in response: String, multiline: Bool = false) -> [String] {
        var text = response.trimmingCharacters(in: .whitespacesAndNewlines)
        if text.hasPrefix("</think>") {
            text = String(text.dropFirst("</think>".count)).trimmingCharacters(in: .whitespacesAndNewlines)
        }
        guard !text.isEmpty else { return [] }

        let lines = text.replacingOccurrences(of: "\r\n", with: "\n")
            .components(separatedBy: "\n")
        var starts = [0]
        var inFence = false
        for index in lines.indices {
            let line = lines[index].trimmingCharacters(in: .whitespaces)
            if line.hasPrefix("```") {
                inFence.toggle()
            } else if index > 0, !inFence, labeledValue(in: line) != nil {
                starts.append(index)
            }
        }
        let ends = Array(starts.dropFirst()) + [lines.count]
        return zip(starts, ends).map { start, end in
            candidate(in: lines[start..<end], multiline: multiline)
        }
    }

    static func matches(
        _ response: String,
        references: [String],
        caseSensitive: Bool = true
    ) -> Bool {
        let accepted = Set(references.map { normalized($0, caseSensitive: caseSensitive) })
        let values = candidates(in: response)
        return !values.isEmpty && values.allSatisfy { value in
            accepted.contains(normalized(value, caseSensitive: caseSensitive))
                || accepted.contains(normalized(withoutInlineMarkup(value), caseSensitive: caseSensitive))
        }
    }

    static func isBareLine(_ response: String) -> Bool {
        let text = response.trimmingCharacters(in: .whitespacesAndNewlines)
        return !text.isEmpty && !text.contains(where: \.isNewline)
            && candidates(in: text) == [text] && withoutInlineMarkup(text) == text
    }

    static func withoutInlineMarkup(_ text: String) -> String {
        var value = text
        while let wrapper = ["**", "__", "`", "*"].first(where: {
            value.hasPrefix($0) && value.hasSuffix($0) && value.count > 2 * $0.count
        }) {
            value = String(value.dropFirst(wrapper.count).dropLast(wrapper.count))
                .trimmingCharacters(in: .whitespaces)
        }
        return value
    }

    static func matchesPattern(_ pattern: String, in response: String) -> Bool {
        guard let expression = try? NSRegularExpression(pattern: pattern) else { return false }
        let values = candidates(in: response)
        return !values.isEmpty && values.allSatisfy { raw in
            let value = withoutInlineMarkup(raw)
            let range = NSRange(value.startIndex..<value.endIndex, in: value)
            return expression.firstMatch(in: value, range: range) != nil
        }
    }

    private static func candidate(in lines: ArraySlice<String>, multiline: Bool) -> String {
        var remaining = lines.drop(while: { $0.trimmingCharacters(in: .whitespaces).isEmpty })
        guard let first = remaining.first?.trimmingCharacters(in: .whitespaces) else { return "" }
        if let labeled = labeledValue(in: first) {
            if !labeled.isEmpty { return labeled }
            remaining = remaining.dropFirst().drop(while: { $0.trimmingCharacters(in: .whitespaces).isEmpty })
        }
        if remaining.first?.trimmingCharacters(in: .whitespaces).hasPrefix("```") == true {
            let body = remaining.dropFirst().prefix(while: { !$0.trimmingCharacters(in: .whitespaces).hasPrefix("```") })
            return (multiline ? body.joined(separator: "\n") : (body.first { !$0.trimmingCharacters(in: .whitespaces).isEmpty } ?? ""))
                .trimmingCharacters(in: .whitespacesAndNewlines)
        }
        if multiline {
            return remaining.prefix(while: { !$0.trimmingCharacters(in: .whitespaces).isEmpty })
                .joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
        }
        return remaining.first?.trimmingCharacters(in: .whitespaces) ?? ""
    }

    private static func labeledValue(in line: String) -> String? {
        guard let colon = line.firstIndex(of: ":") else { return nil }
        var label = line[..<colon].trimmingCharacters(in: .whitespaces)
        var value = line[line.index(after: colon)...].trimmingCharacters(in: .whitespaces)
        if let wrapper = ["**", "__"].first(where: label.hasPrefix) {
            label = String(label.dropFirst(wrapper.count))
            if label.hasSuffix(wrapper) {
                label = String(label.dropLast(wrapper.count))
            } else if value.hasPrefix(wrapper) {
                value = String(value.dropFirst(wrapper.count)).trimmingCharacters(in: .whitespaces)
            } else if value.hasSuffix(wrapper) {
                value = String(value.dropLast(wrapper.count)).trimmingCharacters(in: .whitespaces)
            }
        }
        guard ["answer", "final answer", "correction", "corrected answer"].contains(label.lowercased()) else {
            return nil
        }
        return value
    }

    private static func normalized(_ value: String, caseSensitive: Bool) -> String {
        let text = value.split(whereSeparator: \.isWhitespace).joined(separator: " ")
        return caseSensitive ? text : text.lowercased()
    }
}
