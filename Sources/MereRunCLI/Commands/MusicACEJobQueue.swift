import Foundation
import Hummingbird
import MereRunMusic

actor ACEMusicJobQueue {
    struct Job: Codable, Sendable {
        enum Status: String, Codable, Sendable { case queued, running, pausing, paused, finished, failed, cancelled }
        let id: UUID
        let created: Date
        var status: Status
        var error: String?
    }

    struct Retake: Decodable, Sendable {
        let at: Double
        let seed: UInt64
    }

    struct Artifact: Sendable {
        let data: Data
        let type: String
        var nextFrame: Int?
    }

    private let root: URL
    private let capacity: Int
    private let generation: ACEMusicGeneration
    private var jobs: [UUID: Job] = [:]
    private var pending: [UUID] = []
    private var runner: Task<Void, Never>?
    private var active: (id: UUID, control: ACEMusicControl, task: Task<Void, any Error>)?

    init(root: URL, capacity: Int, generation: ACEMusicGeneration) throws {
        self.root = root
        self.capacity = capacity
        self.generation = generation
        let files = FileManager.default
        try files.createDirectory(at: root, withIntermediateDirectories: true)
        for directory in try files.contentsOfDirectory(at: root, includingPropertiesForKeys: nil) {
            guard let id = UUID(uuidString: directory.lastPathComponent) else { continue }
            let document = directory.appendingPathComponent("job.json")
            guard files.fileExists(atPath: document.path) else { continue }
            var job = try JSONDecoder().decode(Job.self, from: Data(contentsOf: document))
            guard id == job.id else { throw ACEMusicError.invalidRequest("ACE Music job directory and manifest disagree.") }
            if [.queued, .running, .pausing].contains(job.status) {
                job.status = .paused
                try JSONEncoder().encode(job).write(to: document, options: .atomic)
            }
            jobs[id] = job
        }
    }

    func list() -> [Job] { jobs.values.sorted { $0.created < $1.created } }

    func get(_ id: UUID) throws -> Job {
        guard let job = jobs[id] else { throw HTTPError(.notFound) }
        return job
    }

    func submit(_ request: ACEMusicRequest) throws -> Job {
        try checkCapacity()
        let id = UUID()
        _ = try ACEMusicSession.create(directory: session(id), request: request)
        return try enqueue(Job(id: id, created: Date(), status: .queued))
    }

    func retake(_ id: UUID, request: Retake) throws -> Job {
        guard try get(id).status == .finished else { throw HTTPError(.conflict) }
        try checkCapacity()
        let source = try ACEMusicSession.open(directory: session(id))
        let id = UUID()
        _ = try ACEMusicSession.retake(from: source, to: session(id), at: request.at, seed: request.seed)
        return try enqueue(Job(id: id, created: Date(), status: .queued))
    }

    func pause(_ id: UUID) throws -> Job {
        let job = try get(id)
        switch job.status {
        case .queued:
            pending.removeAll { $0 == id }
            try update(id, status: .paused)
        case .running:
            active?.control.pause()
            try update(id, status: .pausing)
        case .paused, .pausing:
            break
        default: throw HTTPError(.conflict)
        }
        return try get(id)
    }

    func resume(_ id: UUID) throws -> Job {
        let job = try get(id)
        guard job.status == .paused || job.status == .failed else { throw HTTPError(.conflict) }
        try checkCapacity()
        return try enqueue(job)
    }

    func cancel(_ id: UUID) throws -> Job {
        let job = try get(id)
        guard job.status != .finished else { throw HTTPError(.conflict) }
        pending.removeAll { $0 == id }
        if active?.id == id { active?.task.cancel() }
        try update(id, status: .cancelled)
        return try get(id)
    }

    func artifact(_ id: UUID, name: String, offset: Int) throws -> Artifact {
        let job = try get(id)
        switch name {
        case "pcm":
            let path = directory(id).appendingPathComponent("audio.f32le")
            guard FileManager.default.fileExists(atPath: path.path) else {
                return Artifact(data: Data(), type: "application/octet-stream", nextFrame: 0)
            }
            let file = try FileHandle(forReadingFrom: path)
            defer { try? file.close() }
            let available = (try file.seekToEnd()) / 8
            let start = min(UInt64(offset), available)
            try file.seek(toOffset: start * 8)
            let count = Int(min(available - start, 48000)) * 8
            let data = try file.read(upToCount: count) ?? Data()
            return Artifact(data: data, type: "application/octet-stream", nextFrame: Int(start) + data.count / 8)
        case "audio":
            guard job.status == .finished else { throw HTTPError(.conflict) }
            return Artifact(data: try Data(contentsOf: directory(id).appendingPathComponent("audio.wav")), type: "audio/wav")
        case "score":
            guard let text = try ACEMusicSession.open(directory: session(id)).score else { throw HTTPError(.notFound) }
            return Artifact(data: Data(text.utf8), type: "text/plain")
        default: throw HTTPError(.notFound)
        }
    }

    private func checkCapacity() throws {
        guard pending.count + (active == nil ? 0 : 1) < capacity else {
            throw HTTPError(.tooManyRequests, message: "The ACE Music queue is full.")
        }
    }

    private func enqueue(_ job: Job) throws -> Job {
        var queued = job
        queued.status = .queued
        queued.error = nil
        try persist(queued)
        pending.append(job.id)
        if runner == nil { runner = Task { await runPending() } }
        return queued
    }

    private func runPending() async {
        defer { runner = nil }
        while !pending.isEmpty {
            let id = pending.removeFirst()
            do {
                try update(id, status: .running)
                let control = ACEMusicControl()
                let directory = directory(id)
                let sessionDirectory = session(id)
                let generation = generation
                let task = Task.detached {
                    let request = try ACEMusicSession.open(directory: sessionDirectory).request
                    let journal = try ACEMusicPCMJournal(path: directory.appendingPathComponent("audio.f32le"))
                    let waveform = try await generation.generate(
                        request, sessionDirectory: sessionDirectory, resume: true, control: control, live: true,
                        progress: ACEMusicCLI.progress
                    ) { try journal.append($0) }
                    try ACEMusicCLI.export(waveform, to: directory.appendingPathComponent("audio.wav"))
                }
                active = (id, control, task)
                defer { active = nil }
                try await task.value
                if try get(id).status != .cancelled { try update(id, status: .finished) }
            } catch ACEMusicError.paused {
                if jobs[id]?.status != .cancelled { try? update(id, status: .paused) }
            } catch is CancellationError {
                try? update(id, status: .cancelled)
            } catch {
                if jobs[id]?.status != .cancelled { try? update(id, status: .failed, error: error.localizedDescription) }
            }
        }
    }

    private func update(_ id: UUID, status: Job.Status, error: String? = nil) throws {
        var job = try get(id)
        job.status = status
        job.error = error
        try persist(job)
    }

    private func persist(_ job: Job) throws {
        try JSONEncoder().encode(job).write(to: directory(job.id).appendingPathComponent("job.json"), options: .atomic)
        jobs[job.id] = job
    }

    private func directory(_ id: UUID) -> URL { root.appendingPathComponent(id.uuidString) }
    private func session(_ id: UUID) -> URL { directory(id).appendingPathComponent("stages") }
}

/// The audio callback owns this writer. Readers only see complete interleaved frames.
private final class ACEMusicPCMJournal: @unchecked Sendable {
    private let file: FileHandle
    private var skip: Int

    init(path: URL) throws {
        if !FileManager.default.fileExists(atPath: path.path) {
            try Data().write(to: path)
        }
        file = try FileHandle(forWritingTo: path)
        let old = try file.seekToEnd()
        let complete = old - old % 8
        if complete != old { try file.truncate(atOffset: complete); try file.seek(toOffset: complete) }
        skip = Int(complete / 4)
    }

    deinit { try? file.close() }

    func append(_ samples: [Float]) throws {
        let retained = min(skip, samples.count)
        skip -= retained
        if retained < samples.count {
            let bytes = samples.dropFirst(retained).withUnsafeBytes { Data($0) }
            try file.write(contentsOf: bytes)
        }
    }
}
