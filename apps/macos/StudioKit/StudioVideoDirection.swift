import Foundation
import MereRunContract
import UniformTypeIdentifiers

package enum StudioVideoWorkflow: String, CaseIterable, Codable, Sendable {
    case text, image, endpoints, keyframes, audio, reference

    package var title: String {
        switch self {
        case .text: "Text"
        case .image: "Image"
        case .endpoints: "First & last"
        case .keyframes: "Keyframes"
        case .audio: "Audio"
        case .reference: "Video"
        }
    }

    package var symbol: String {
        switch self {
        case .text: "text.alignleft"
        case .image: "photo"
        case .endpoints: "rectangle.on.rectangle"
        case .keyframes: "diamond.inset.filled"
        case .audio: "waveform"
        case .reference: "film"
        }
    }

    package var promptHint: String {
        switch self {
        case .text: "Describe the shot, subject and camera movement"
        case .image: "Describe what starts moving in the image"
        case .endpoints: "Describe the motion between the two frames"
        case .keyframes: "Describe how the shot moves through the keyframes"
        case .audio: "Describe the performance and how it follows the sound"
        case .reference: "Describe the new shot guided by the source video"
        }
    }

    package var needsFull: Bool { self == .audio || self == .keyframes }
    package var supportsRecipes: Bool { self == .text || self == .image || self == .endpoints }
}

package enum StudioVideoRecipe: String, Codable, CaseIterable, Sendable {
    case standard = "Standard"
    case hq = "HQ"
    case dfr = "DFR"
}

package struct StudioVideoGuide: Equatable, Identifiable, Codable, Sendable {
    package var id = UUID()
    package var path: String
    package var frame: Int
    package var strength: Double = 1
    package init(path: String, frame: Int, strength: Double = 1) {
        self.path = path
        self.frame = frame
        self.strength = strength
    }
}

/// Park inactive inputs with the prompt. Only the selected workflow contributes to a request.
package struct StudioVideoDirection: Codable, Equatable, Sendable {
    package var workflow: StudioVideoWorkflow
    package var recipe: StudioVideoRecipe = .standard
    package var guides: [StudioVideoGuide] = []
    package var reference = ""
    package var referenceStrength = 1.0
    package var adapter = ""
    package var adapterStrength = 1.0
    package init(_ workflow: StudioVideoWorkflow) { self.workflow = workflow }

    var forRun: Self {
        var active = Self(workflow)
        if workflow.supportsRecipes { active.recipe = recipe }
        if workflow == .keyframes { active.guides = sortedGuides }
        if workflow == .reference {
            active.reference = reference
            active.referenceStrength = referenceStrength
            active.adapter = adapter
            active.adapterStrength = adapterStrength
        }
        return active
    }

    package var sortedGuides: [StudioVideoGuide] { guides.sorted { $0.frame < $1.frame } }

    package mutating func distribute(lastFrame: Int) {
        let count = guides.count
        guides = sortedGuides
        for index in guides.indices {
            guides[index].frame = Int((Double(index) * Double(lastFrame) / Double(max(1, count - 1))).rounded())
        }
    }

    package mutating func append(_ paths: [String], lastFrame: Int) {
        if guides.isEmpty {
            guides = paths.map { StudioVideoGuide(path: $0, frame: 0) }
            distribute(lastFrame: lastFrame)
            return
        }
        for path in paths {
            let points = [0] + sortedGuides.map(\.frame) + [lastFrame]
            let interval = zip(points, points.dropFirst()).max { $0.1 - $0.0 < $1.1 - $1.0 }
            let frame: Int
            if points[1] > 0 { frame = 0 }
            else if points[points.count - 2] < lastFrame { frame = lastFrame }
            else if let interval { frame = interval.0 + (interval.1 - interval.0) / 2 }
            else { frame = 0 }
            guides.append(StudioVideoGuide(path: path, frame: frame))
        }
    }

    package func modelIssue(scope: StudioOptionScope) -> String? {
        if (workflow.needsFull || (workflow.supportsRecipes && recipe != .standard))
            && !scope.uses(CommandFlags.VideoGenerate.ltxPipeline, "keyframe-interpolation") {
            return "Choose LTX 2.5 Full for this workflow."
        }
        return nil
    }

    package func issue(start: String, end: String, audio: String, lastFrame: Int) -> String? {
        switch workflow {
        case .text: break
        case .image, .endpoints:
            if start.isBlank { return "Add a starting image." }
            if workflow == .endpoints && end.isBlank { return "Add an ending image." }
        case .audio:
            if audio.isBlank { return "Choose a soundtrack to drive the shot." }
            if !end.isBlank && start.isBlank { return "Add a starting image before the ending image." }
        case .keyframes:
            if guides.count < 2 { return "Add at least two images to interpolate between keyframes." }
            if guides.contains(where: { $0.path.isBlank || $0.path.contains(":") }) {
                return "Use image paths without a colon for timed keyframes."
            }
            if guides.contains(where: { !(0...lastFrame).contains($0.frame) }) {
                return "Keep keyframes within frames 0–\(lastFrame) or space them evenly."
            }
            if Set(guides.map(\.frame)).count != guides.count { return "Place each image on a different frame." }
            if guides.contains(where: { !(0...1).contains($0.strength) }) { return "Use keyframe strengths from 0 to 1." }
        case .reference:
            if reference.isBlank { return "Choose a reference video." }
            if adapter.isBlank { return "Choose a compatible IC-LoRA for the reference video." }
            if !(0...1).contains(referenceStrength) || !adapterStrength.isFinite || adapterStrength <= 0 {
                return "Use a reference strength from 0 to 1 and a positive adapter strength."
            }
        }
        return nil
    }
}

extension StudioOptionScope {
    package var supportsVideoDirection: Bool {
        family != nil && allows(CommandFlags.VideoGenerate.imageConditioning)
    }
}

extension StudioDraft {
    package static let fullVideoModel = "video-ltx25-full-bf16"
    package static let distilledVideoModel = "video-ltx25-distilled-bf16"

    package var videoWorkflow: StudioVideoWorkflow {
        if let videoDirection { return videoDirection.workflow }
        if !audioPath.isBlank { return .audio }
        if !endImagePath.isBlank { return .endpoints }
        return inputPath.isBlank ? .text : .image
    }

    package var direction: StudioVideoDirection {
        get { videoDirection ?? StudioVideoDirection(videoWorkflow) }
        set { videoDirection = newValue }
    }

    package mutating func selectVideo(_ workflow: StudioVideoWorkflow, fullAvailable: Bool) {
        direction.workflow = workflow
        if workflow.needsFull {
            if !fullAvailable { model = Self.fullVideoModel }
            videoQuality = .final
        }
    }

    package var videoLastFrame: Int {
        Self.videoLastFrame(frames: numFrames, seconds: useDuration ? durationSeconds : nil, fps: fps)
    }

    static func videoLastFrame(frames: Int, seconds: Double?, fps: Int) -> Int {
        if let seconds {
            let value = ((seconds * Double(fps) - 1) / 8).rounded()
            return min(max(1, Int(exactly: value) ?? 1), Int.max / 8) * 8
        }
        return (max(9, frames) - 1) / 8 * 8
    }

    package var videoSeconds: Double { Double(videoLastFrame + 1) / Double(max(1, fps)) }

    package func videoWorkflowIssue(scope: StudioOptionScope) -> String? {
        direction.modelIssue(scope: scope) ?? videoDirectionIssue
    }

    package var videoDirectionIssue: String? {
        direction.issue(start: inputPath, end: endImagePath, audio: audioPath, lastFrame: videoLastFrame)
    }

    package var videoReferencePath: String {
        get { direction.reference }
        set { direction.reference = newValue }
    }

    package var videoGuidePaths: String {
        get { direction.guides.map(\.path).joined(separator: "\n") }
        set {
            let paths = CommandArguments.lineList(newValue)
            var next = direction
            next.guides.removeAll { !paths.contains($0.path) }
            let existing = Set(next.guides.map(\.path))
            next.append(paths.filter { !existing.contains($0) }, lastFrame: videoLastFrame)
            direction = next
        }
    }

    package static var videoReferenceSlot: StudioAttachmentSlot {
        StudioAttachmentSlot(
            id: "referenceVideo", label: "Source video", acceptedTypes: [.movie, .video], storage: .path(\.videoReferencePath)
        )
    }

    package static var videoGuideSlot: StudioAttachmentSlot {
        StudioAttachmentSlot(id: "keyframes", label: "Keyframes", acceptedTypes: [.image], storage: .pathList(\.videoGuidePaths))
    }

    package func videoInputs(from slots: [StudioAttachmentSlot]) -> [StudioAttachmentSlot] {
        switch videoWorkflow {
        case .text: return []
        case .image: return slots.filter { $0.id == "startFrame" }
        case .endpoints: return slots.filter { $0.id != "audio" }
        case .audio: return slots.sorted { $0.id == "audio" && $1.id != "audio" }
        case .reference: return [Self.videoReferenceSlot]
        case .keyframes: return [Self.videoGuideSlot]
        }
    }
}

package enum StudioRetakeTracks: String, CaseIterable, Sendable {
    case video = "Video"
    case audio = "Audio"
    case both = "Both"
}

extension StudioConsoleDraft {
    package var retakeTracks: StudioRetakeTracks {
        get {
            if self["--preserve-audio"].flag == true { return .video }
            if self["--preserve-video"].flag == true { return .audio }
            return .both
        }
        set {
            self["--preserve-audio"] = .flag(newValue == .video)
            self["--preserve-video"] = .flag(newValue == .audio)
        }
    }

    package var retakeIssue: String? {
        guard let start = self["--start-time"].numericValue, let end = self["--end-time"].numericValue,
              start.isFinite, end.isFinite, start >= 0, end > start else {
            return "Set a nonnegative start before the end of the retake."
        }
        if self["--preserve-audio"].flag == true && self["--preserve-video"].flag == true {
            return "Select video, audio or both to regenerate."
        }
        return nil
    }
}

extension StudioConsoleDraft {
    /// Restore the same ordered conditions the video composer wrote to a Library row.
    func applyVideoChanges(from previous: Self, to draft: inout StudioDraft) {
        func changed(_ flags: String...) -> Bool { flags.contains { self[$0] != previous[$0] } }
        if changed("--duration", "--num-frames") { draft.useDuration = !text("--duration").isBlank }
        if changed("--ltx-preset", "--dfr") {
            draft.direction.recipe = self["--dfr"].flag == true ? .dfr : text("--ltx-preset") == "hq" ? .hq : .standard
        }
        if changed("--image-conditioning", "--ltx-pipeline") {
            let guides = CommandArguments.lineList(text("--image-conditioning")).compactMap { row -> StudioVideoGuide? in
                let fields = row.split(separator: ":", omittingEmptySubsequences: false)
                guard fields.count >= 2, let frame = Int(fields[0]) else { return nil }
                let strength = fields.count > 2 ? Double(fields[2]) ?? 1 : 1
                return StudioVideoGuide(path: String(fields[1]), frame: frame, strength: strength)
            }
            draft.direction.guides = guides
            if !guides.isEmpty || text("--ltx-pipeline") == "keyframe-interpolation" {
                draft.direction.workflow = .keyframes
                return
            }
        }
        if changed("--video-conditioning", "--lora"), !text("--video-conditioning").isBlank {
            draft.direction.workflow = .reference
            (draft.direction.reference, draft.direction.referenceStrength) = Self.weightedPath(text("--video-conditioning"))
            // The composer appends its IC-LoRA after any additional style adapters.
            var adapters = CommandArguments.lineList(text("--lora"))
            (draft.direction.adapter, draft.direction.adapterStrength) = Self.weightedPath(adapters.popLast() ?? "")
            draft.videoLoRAs = adapters.isEmpty ? nil : adapters.joined(separator: "\n")
            return
        }
        if changed("--image", "--end-image", "--audio", "--video-conditioning", "--image-conditioning") {
            if !text("--audio").isBlank { draft.direction.workflow = .audio }
            else if !text("--end-image").isBlank { draft.direction.workflow = .endpoints }
            else if !text("--image").isBlank { draft.direction.workflow = .image }
            else { draft.direction.workflow = .text }
        }
    }

    private static func weightedPath(_ value: String) -> (String, Double) {
        guard let index = value.lastIndex(of: "="), let strength = Double(value[value.index(after: index)...]) else {
            return (value, 1)
        }
        return (String(value[..<index]), strength)
    }
}
