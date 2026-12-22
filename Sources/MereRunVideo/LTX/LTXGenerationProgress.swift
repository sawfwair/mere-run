/// Reports the stage an LTX generation has reached. The denoising loops are free
/// functions several calls below the operation that owns the event handler, so
/// the handler travels with the task instead of through every signature.
enum LTXGenerationProgress {
    typealias Handler = @Sendable (_ stage: String, _ step: Int, _ totalSteps: Int) -> Void

    @TaskLocal static var handler: Handler?

    /// A stage whose length is not known in advance.
    static func begin(_ stage: String) {
        handler?(stage, 0, 0)
    }

    /// Call at the top of each step. Every loop evaluates its latents before the
    /// next step begins, so `step` counts work that has really finished.
    static func denoising(step: Int, of totalSteps: Int) {
        handler?("denoising", step, totalSteps)
    }
}
