extension MereRunCapabilityCatalog {
    package static let mingDesignLayerModelID = "image-ming-design-layer"
    package static let mingDesignLayerRepository = "mlx-community/Ming-Image-0.2-Design-Layer-4bit"

    enum ImageLayersFamily: String, MereRunFamilyID {
        case mingDesignLayer = "ming-design-layer"
    }

    public static let imageDecompose = MereRunCommandCapability(
        id: "image.decompose",
        command: ["image", "decompose"],
        title: "Decompose an image into layers",
        summary: "Extract an ordered stack of transparent PNGs with Ming-Image 0.2 Design Layer.",
        arguments: [.init(name: "image", label: "Source image", kind: .file, required: true)],
        options: [
            .init(flag: "--prompt", aliases: ["-p"], label: "Layer plan", kind: .string, group: Group.prompt, tier: .essential),
            .init(flag: "--box", label: "Box (x1,y1,x2,y2[,label], 0–999)", kind: .string, repeatable: true,
                  group: Group.inputs, tier: .standard),
            .init(flag: "--num-layers", label: "Layer count", kind: .integer, group: Group.sampling,
                  tier: .essential, range: .init(min: 1, max: 12, step: 1)),
            .init(flag: "--resolution", label: "Resolution bucket", kind: .choice, choices: ["512", "1024"],
                  defaultValue: "512", group: Group.sampling, tier: .essential),
            .init(flag: "--seed", label: "Seed", kind: .integer, defaultValue: "42", group: Group.sampling,
                  tier: .standard, range: .init(min: 0)),
            .init(flag: "--steps", label: "Steps", kind: .integer, defaultValue: "12", group: Group.sampling,
                  tier: .expert, range: .init(min: 1, max: 100)),
            .init(flag: "--cfg", label: "CFG scale", kind: .number, defaultValue: "2.0", group: Group.sampling,
                  tier: .expert, range: .init(min: 1, max: 20, step: 0.1)),
            .init(flag: "--model", aliases: ["-m"], label: "Model", kind: .string, group: Group.modelAndAdapters, tier: .essential),
            .init(flag: "--output-dir", aliases: ["-o"], label: "Layer bundle", kind: .directory,
                  required: true, group: Group.output, tier: .standard),
            progressJSONOption, receiptOption
        ],
        output: .init(kind: .directory, flag: "--output-dir"),
        routing: .init(
            modelFlags: ["--model"], defaultModels: [.always(mingDesignLayerModelID)],
            families: [.init(ImageLayersFamily.mingDesignLayer, title: "Ming Image 0.2 Design Layer", models: [mingDesignLayerModelID])]
        )
    )
}
