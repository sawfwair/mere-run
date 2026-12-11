import ArgumentParser
import AudioCore
import Foundation
import Hummingbird
import MereRunExecution
import MereRunMusic
import NIOCore

struct MusicACEServe: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "ace-serve", abstract: "Run a local queue for native ACE Music generation.",
        discussion: "ACE Music · acemusic.ai. The service listens on the local machine."
    )

    @Option(name: .shortAndLong, help: "Local ACE Music checkpoint directory.") var model: String
    @Option(name: .shortAndLong, help: "Directory for queued jobs and reusable stages.") var output: String
    @Option(name: .long, help: "Loopback port.") var port = 8083
    @Option(name: .long, help: "Maximum number of running and queued jobs.") var maxPending = 16
    @Option(name: .long, help: "Bearer token for local clients, or set MERERUN_API_KEY.") var apiKey: String?
    @Flag(name: .long, help: "Confirm acceptance of the ACE Music V1 Flash Community License Agreement.") var acceptModelLicense = false

    func validate() throws {
        try ACEMusicCLI.validateLicense(acceptModelLicense)
        guard (1...65535).contains(port), (1...128).contains(maxPending) else {
            throw ValidationError("Invalid port or queue capacity.")
        }
    }

    func run() async throws {
        try MLXBundleSupport.ensureAvailable(quiet: false)
        let generation = ACEMusicGeneration(directory: YuE2Transcribe.url(model))
        try generation.validateFiles()
        let root = YuE2Transcribe.url(output)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        guard let lease = try RunDirectoryLease.acquire(in: root, filename: ".ace-service.lock") else {
            throw ValidationError("An ACE Music service already owns this directory.")
        }
        defer { lease.release() }
        let queue = try ACEMusicJobQueue(root: root, capacity: maxPending, generation: generation)
        let key = apiKey ?? ProcessInfo.processInfo.environment["MERERUN_API_KEY"]
        let application = Application(router: Self.router(queue: queue, apiKey: key),
                                      configuration: .init(address: .hostname("127.0.0.1", port: port)))
        CLIStderr.write("ACE Music job API at http://127.0.0.1:\(port)/v1/jobs\n")
        try await application.runService()
    }

    static func router(queue: ACEMusicJobQueue, apiKey: String?) -> Router<BasicRequestContext> {
        let router = Router()
        @Sendable func authorize(_ request: Request) throws {
            // Reject browser cross-origin requests to the loopback service.
            if request.headers[.origin] != nil { throw HTTPError(.forbidden) }
            if let apiKey, !apiKey.isEmpty, request.headers[.authorization] != "Bearer \(apiKey)" {
                throw HTTPError(.unauthorized)
            }
        }
        router.get("/health") { request, _ in
            try authorize(request)
            return try json(["status": "ok", "runtime": "native-swift-mlx"])
        }
        router.post("/v1/jobs") { request, _ in
            try authorize(request)
            let value: ACEMusicRequest = try await decode(request)
            return try await json(queue.submit(value), status: .accepted)
        }
        router.get("/v1/jobs") { request, _ in
            try authorize(request)
            return try await json(queue.list())
        }
        router.get("/v1/jobs/:id") { request, context in
            try authorize(request)
            return try await json(queue.get(id(in: context)))
        }
        router.post("/v1/jobs/:id/pause") { request, context in
            try authorize(request)
            return try await json(queue.pause(id(in: context)))
        }
        router.post("/v1/jobs/:id/resume") { request, context in
            try authorize(request)
            return try await json(queue.resume(id(in: context)))
        }
        router.post("/v1/jobs/:id/cancel") { request, context in
            try authorize(request)
            return try await json(queue.cancel(id(in: context)))
        }
        router.post("/v1/jobs/:id/retake") { request, context in
            try authorize(request)
            let fork: ACEMusicJobQueue.Retake = try await decode(request)
            return try await json(queue.retake(id(in: context), request: fork), status: .accepted)
        }
        router.get("/v1/jobs/:id/:artifact") { request, context in
            try authorize(request)
            let artifact = context.parameters.get("artifact") ?? ""
            let offset = request.uri.queryParameters.get("offset") ?? "0"
            guard let frame = Int(offset), frame >= 0 else {
                throw HTTPError(.badRequest, message: "Offset must be a nonnegative stereo frame index.")
            }
            let part = try await queue.artifact(id(in: context), name: artifact, offset: frame)
            var headers: HTTPFields = [.contentType: part.type]
            if let next = part.nextFrame { headers[HTTPFields.Element.Name("X-ACE-Next-Frame")!] = String(next) }
            return Response(status: .ok, headers: headers, body: .init(byteBuffer: ByteBuffer(bytes: part.data)))
        }
        router.get("/v1/examples") { request, _ in
            try authorize(request)
            return try json(MusicACEExamples.list())
        }
        return router
    }

    private static func id(in context: BasicRequestContext) throws -> UUID {
        guard let field = context.parameters.get("id"), let id = UUID(uuidString: field) else { throw HTTPError(.notFound) }
        return id
    }

    private static func decode<T: Decodable>(_ request: Request) async throws -> T {
        guard request.headers[.contentType]?.lowercased().contains("application/json") == true else {
            throw HTTPError(.badRequest, message: "Content-Type must be application/json.")
        }
        let bytes = try await request.body.collect(upTo: 1_048_576)
        do { return try JSONDecoder().decode(T.self, from: Data(bytes.readableBytesView)) }
        catch { throw HTTPError(.badRequest, message: error.localizedDescription) }
    }

    private static func json(_ object: some Encodable, status: HTTPResponse.Status = .ok) throws -> Response {
        let data = try JSONEncoder().encode(object)
        return Response(status: status, headers: [.contentType: "application/json"],
                        body: .init(byteBuffer: ByteBuffer(bytes: data)))
    }
}
