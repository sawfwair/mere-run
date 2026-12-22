import ArgumentParser

struct Image: ParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "image",
        abstract: "Generate and validate image models.",
        subcommands: [
            ImageDataset.self,
            ImageGenerate.self,
            ImageDecompose.self,
            ImageReconstruct3D.self,
            ImageReconstruct3DTrellis2.self,
            ImageReconstruct3DMultiview.self,
            ImageRunPlan.self,
            ImageTrainLoRA.self,
            ImageUpscale.self,
            ImageVisualizeRun.self,
            ImageValidate.self,
        ]
    )
}
