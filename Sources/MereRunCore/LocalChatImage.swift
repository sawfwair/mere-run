import Foundation
import MediaIO

enum LocalChatImage {
    static func decode(_ reference: String) throws -> MediaImage {
        if reference.hasPrefix("data:") {
            guard let comma = reference.firstIndex(of: ","), reference[..<comma].contains(";base64"),
                  let data = Data(base64Encoded: String(reference[reference.index(after: comma)...])) else {
                throw ChatRequestIssue("image", "invalid base64 image")
            }
            return try MediaImageIO.decode(data: data)
        }
        if let url = URL(string: reference), let scheme = url.scheme {
            guard scheme == "file" else { throw ChatRequestIssue("image", "use a local file or base64 data URL") }
            return try MediaImageIO.decode(url)
        }
        return try MediaImageIO.decode(URL(fileURLWithPath: (reference as NSString).expandingTildeInPath))
    }
}
