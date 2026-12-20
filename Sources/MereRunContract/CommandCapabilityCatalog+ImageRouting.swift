import Foundation

extension MereRunCapabilityCatalog {
    /// `image generate` runtimes. The CLI reads the family and engine from the model's
    /// `mererun_model.json`; FLUX.2-dev shares the Klein engine but ignores negative prompts, and
    /// Qwen-Image-Edit Lightning is the edit engine with fixed steps and guidance. Cosmos3-Super
    /// is the distilled text-to-image checkpoint that `video cosmos3` also runs.
    enum ImageGenerateFamily: String, MereRunFamilyID {
        case nemotronImage = "nemotron-image"
        case h3Image = "h3-image"
        case flux3
        case flux1
        case klein
        case flux2Dev = "flux2-dev"
        case zimage
        case hidream
        case sensenova
        case krea
        case qwen21 = "qwen-21"
        case qwen21Turbo = "qwen-21-turbo"
        case qwenEdit = "qwen-edit"
        case qwenEditLightning = "qwen-edit-lightning"
        case ideogram
        case ideogram46 = "ideogram-4.6"
        case cosmos3Super = "cosmos3-super"
    }

    /// `image train-lora` trainers: Krea 2 trains the Raw base, and every FLUX.2 Klein model goes
    /// through the Klein trainer. Only the Klein base models are listed; the distilled ones are
    /// identified from their manifest and get the same surface.
    enum ImageTrainLoRAFamily: String, MereRunFamilyID {
        case krea
        case klein
    }

    enum TripoSRFamily: String, MereRunFamilyID {
        case tripoSR = "triposr"
    }

    enum Trellis2Family: String, MereRunFamilyID {
        case trellis2
    }

    enum FLiToFamily: String, MereRunFamilyID {
        case flito
    }

    enum InstantMeshFamily: String, MereRunFamilyID {
        case instantMesh = "instantmesh"
    }

    enum ImageValidateFamily: String, MereRunFamilyID {
        case validationSuites = "validation-suites"
    }

    static let imageGenerateRouting = MereRunCapabilityRouting(
        modelFlags: ["--model"],
        defaultModels: [.always("image-zimage-turbo-4bit")],
        families: [
            .init(ImageGenerateFamily.nemotronImage, title: "Nemotron Labs Image 30B-A3B", models: ["image-nemotron-labs-30b-a3b-q6", "image-nemotron-labs-30b-a3b-q8", "image-nemotron-labs-30b-a3b"]),
            .init(ImageGenerateFamily.h3Image, title: "MiniMax-H3-Image", models: ["image-minimax-h3"]),
            .init(ImageGenerateFamily.flux3, title: "FLUX 3 Klein", models: ["image-flux3-klein"]),
            .init(ImageGenerateFamily.flux1, title: "FLUX.1-dev", models: ["image-flux1-dev"]),
            .init(
                ImageGenerateFamily.klein,
                title: "FLUX.2 Klein",
                models: [
                    "image-flux2-klein-4b-4bit", "image-flux2-klein-4b-bf16", "image-flux2-klein-9b-bf16", "image-flux2-klein-base-4b", "image-flux2-klein-base-9b",
                    "image-bonsai-binary", "image-bonsai-ternary"
                ]
            ),
            .init(ImageGenerateFamily.flux2Dev, title: "FLUX.2-dev", models: ["image-flux2-dev"]),
            .init(
                ImageGenerateFamily.zimage,
                title: "Z-Image",
                models: ["image-zimage-turbo-4bit", "image-zimage-turbo", "image-zimage-base"]
            ),
            .init(ImageGenerateFamily.hidream, title: "HiDream-O1", models: ["image-hidream-o1", "image-hidream-o1-dev"]),
            .init(ImageGenerateFamily.sensenova, title: "SenseNova U1.5", models: ["image-sensenova-u1-5-8b-mot"]),
            .init(ImageGenerateFamily.krea, title: "Krea 2", models: ["image-krea2-turbo", "image-krea2-raw"]),
            .init(ImageGenerateFamily.qwen21, title: "Qwen-Image 2.1", models: ["image-qwen-21"]),
            .init(ImageGenerateFamily.qwen21Turbo, title: "Qwen-Image 2.1 Turbo", models: ["image-qwen-21-turbo"]),
            .init(ImageGenerateFamily.qwenEdit, title: "Qwen-Image-Edit", models: ["image-qwen-edit-2511"]),
            .init(
                ImageGenerateFamily.qwenEditLightning,
                title: "Qwen-Image-Edit Lightning",
                models: ["image-qwen-edit-2511-lightning"]
            ),
            .init(ImageGenerateFamily.ideogram, title: "Ideogram 4", models: ["image-ideogram4-sdnq-uint4"]),
            .init(ImageGenerateFamily.ideogram46, title: "Ideogram 4.6 Dev",
                  models: ["image-ideogram4-6-dev", "image-ideogram4-6-dev-mlx-8bit"]),
            .init(
                ImageGenerateFamily.cosmos3Super,
                title: "Cosmos3-Super 4-Step",
                models: ["image-cosmos3-super-t2i-4step"]
            )
        ],
        excludedModels: .models(
            ["image-flux2-klein-shared"],
            reason: "It holds the components the Klein models share; pick a Klein model such as `image-flux2-klein-4b-4bit`."
        )
    )

    static let imageTrainLoRARouting = MereRunCapabilityRouting(
        modelFlags: ["--model"],
        defaultModels: [
            .init(whenAny: [.init(flag: "--recipe", values: ["klein-fast-style"])], models: ["image-flux2-klein-base-9b"]),
            .always("image-krea2-raw")
        ],
        families: [
            .init(ImageTrainLoRAFamily.krea, title: "Krea 2", models: ["image-krea2-raw"]),
            .init(ImageTrainLoRAFamily.klein, title: "FLUX.2 Klein", models: ["image-flux2-klein-base-9b", "image-flux2-klein-base-4b"])
        ],
        excludedModels: .models(
            ["image-krea2-turbo"],
            reason: "Krea 2 Turbo is distilled and can't be trained; train on `image-krea2-raw` and load the LoRA on Turbo."
        ).and(
            ["image-zimage-base"],
            reason: "mere.run trains Krea 2 and FLUX.2 Klein LoRAs only; use `image-krea2-raw` or `image-flux2-klein-base-9b`."
        )
    )

    static let imageReconstruct3DRouting = MereRunCapabilityRouting(
        modelFlags: ["--model"],
        defaultModels: [.always("image-3d-triposr")],
        families: [.init(TripoSRFamily.tripoSR, title: "TripoSR", models: ["image-3d-triposr"])]
    )

    static let imageReconstruct3DTrellis2Routing = MereRunCapabilityRouting(
        modelFlags: ["--model"],
        defaultModels: [.always("image-3d-trellis2-4b")],
        families: [.init(Trellis2Family.trellis2, title: "TRELLIS.2", models: ["image-3d-trellis2-4b"])]
    )

    static let visionImageTo3DFLiToRouting = MereRunCapabilityRouting(
        modelFlags: ["--model"],
        defaultModels: [.always("image-3d-flito-1step")],
        families: [
            .init(FLiToFamily.flito, title: "FLiTo", models: [
                "image-3d-flito-1step", "image-3d-flito-4step-mfinit", "image-3d-flito-4step-dmdinit"
            ])
        ]
    )

    static let imageReconstruct3DMultiviewRouting = MereRunCapabilityRouting(
        modelFlags: ["--model"],
        defaultModels: [.always("image-3d-instantmesh-base")],
        families: [.init(InstantMeshFamily.instantMesh, title: "InstantMesh", models: ["image-3d-instantmesh-base"])]
    )

    /// No `--model`: `--family` chooses which suite runs, over the same option surface.
    static let imageValidateRouting = MereRunCapabilityRouting(
        modelFlags: [],
        families: [.init(ImageValidateFamily.validationSuites, title: "Image validation suites", models: [])]
    )
}
