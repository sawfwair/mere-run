extension MereRunCapabilityCatalog {
    private enum ImageUpscaleFamily: String, MereRunFamilyID {
        case kandinsky = "kandinsky-imagesr"
    }

    public static let imageUpscale = MereRunCommandCapability(
        id: "image.upscale",
        command: ["image", "upscale"],
        title: "Upscale an image",
        summary: "Enhance or upscale an image with native Kandinsky ImageSR 2.0.",
        arguments: [.init(name: "image", label: "Input image", kind: .file, required: true)],
        options: [
            .init(flag: "--model", aliases: ["-m"], label: "Model", kind: .string, defaultValue: "image-kandinsky-imagesr-2"),
            .init(flag: "--model-path", label: "Model path", kind: .directory),
            .init(flag: "--output", aliases: ["-o"], label: "Output PNG", kind: .file),
            .init(flag: "--scale", label: "Scale", kind: .choice,
                choices: ["1", "2", "4"], defaultValue: "4", choiceSpellings: .number),
            .init(flag: "--creativity", label: "Creativity", kind: .integer,
                defaultValue: "4", range: .init(min: 0, max: 8, step: 1)),
            .init(flag: "--quiet", aliases: ["-q"], label: "Quiet", kind: .boolean)
        ],
        output: .init(kind: .file, fileExtension: "png", flag: "--output"),
        routing: .init(
            modelFlags: ["--model"],
            defaultModels: [.always("image-kandinsky-imagesr-2")],
            families: [
                .init(ImageUpscaleFamily.kandinsky, title: "Kandinsky ImageSR 2.0", models: ["image-kandinsky-imagesr-2"])
            ]
        )
    )
}
