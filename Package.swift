// swift-tools-version: 6.1
import Foundation
import PackageDescription

let packageRoot = URL(fileURLWithPath: #filePath).deletingLastPathComponent()

func packagePath(_ relativePath: String) -> URL {
  packageRoot.appendingPathComponent(relativePath, isDirectory: false)
}

func packagePathExists(_ relativePath: String) -> Bool {
  FileManager.default.fileExists(atPath: packagePath(relativePath).path)
}

func packageDirectoryContainsSwiftSources(_ relativePath: String) -> Bool {
  let url = packagePath(relativePath)
  var isDirectory: ObjCBool = false
  let fileManager = FileManager.default
  guard fileManager.fileExists(atPath: url.path, isDirectory: &isDirectory), isDirectory.boolValue else {
    return false
  }
  guard let enumerator = fileManager.enumerator(
    at: url,
    includingPropertiesForKeys: [.isRegularFileKey],
    options: [.skipsHiddenFiles]
  ) else {
    return false
  }
  for case let sourceURL as URL in enumerator where sourceURL.pathExtension == "swift" {
    return true
  }
  return false
}

#if os(Linux)
let hostIsLinux = true
#else
let hostIsLinux = false
#endif

#if arch(x86_64)
let hostArch = "x86_64"
#elseif arch(arm64)
let hostArch = "arm64"
#else
let hostArch = "unknown"
#endif

let packagePlatformOverride = ProcessInfo.processInfo.environment["MERERUN_PACKAGE_PLATFORM"]?.lowercased()
let isLinuxPackage = if packagePlatformOverride == "linux" {
  true
} else if packagePlatformOverride == "darwin" || packagePlatformOverride == "macos" {
  false
} else {
  hostIsLinux
}

let packagePlatforms: [SupportedPlatform]? = isLinuxPackage ? nil : [.macOS(.v15), .iOS(.v18)]
let useLinuxPrebuiltMLX = isLinuxPackage
  && ProcessInfo.processInfo.environment["MERERUN_MLX_SWIFT_LINKAGE"]?.lowercased() == "cuda-prebuilt"
let prebuiltMLXBuildRoot = ProcessInfo.processInfo.environment["MERERUN_MLX_SWIFT_BUILD_DIR"]
  ?? packagePath(".build/native/linux-\(hostArch)/build/mlx-swift-cuda-smoke").path
let prebuiltMLXSourceRoot = ProcessInfo.processInfo.environment["MERERUN_MLX_SWIFT_SOURCE_DIR"]
  ?? packagePath(".build/native/src/mlx-swift").path
let prebuiltMLXSwiftSettings: [SwiftSetting] = useLinuxPrebuiltMLX
  ? [
      .unsafeFlags([
        "-I", prebuiltMLXBuildRoot,
        "-I", "\(prebuiltMLXBuildRoot)/swift",
        "-I", "\(prebuiltMLXSourceRoot)/Source/Cmlx/include",
        "-I", "\(prebuiltMLXBuildRoot)/_deps/mlx-c-src",
        "-I", "\(prebuiltMLXBuildRoot)/_deps/swift-numerics-src/Sources/_NumericsShims/include"
      ])
    ]
  : []
let linuxPackageSwiftSettings: [SwiftSetting] = isLinuxPackage
  ? [
      .unsafeFlags([
        "-strict-concurrency=targeted"
      ])
    ]
  : []
let commonSwiftSettings: [SwiftSetting] = [
  .interoperabilityMode(.Cxx)
] + prebuiltMLXSwiftSettings + linuxPackageSwiftSettings
// Check known source files first. Recursive URL enumeration can block on
// the macOS volume metadata service even for a local checkout.
let hasMediaIOTarget = packagePathExists("Sources/MediaIO/AppleMediaAudioIO.swift")
  || packageDirectoryContainsSwiftSources("Sources/MediaIO")

func mlxDependency(_ name: String) -> [Target.Dependency] {
  useLinuxPrebuiltMLX ? [] : [.product(name: name, package: "mlx-swift")]
}

func shellSplit(_ value: String) -> [String] {
  value.split(whereSeparator: { $0 == " " || $0 == "\n" || $0 == "\t" }).map(String.init)
}

let prebuiltMLXExtraLinkFlags = ProcessInfo.processInfo.environment["MERERUN_MLX_SWIFT_LINK_FLAGS"].map(shellSplit) ?? []
let prebuiltMLXLinkerSettings: [LinkerSetting] = useLinuxPrebuiltMLX
  ? [
      .unsafeFlags([
        "-L", prebuiltMLXBuildRoot,
        "-L", "\(prebuiltMLXBuildRoot)/_deps/mlx-c-build",
        "-L", "\(prebuiltMLXBuildRoot)/_deps/mlx-build",
        "-L", "\(prebuiltMLXBuildRoot)/_deps/mlx-build/mlx/io",
        "-L", "\(prebuiltMLXBuildRoot)/lib",
        "-lMLXOptimizers",
        "-lMLXNN",
        "-lMLXRandom",
        "-lMLXFast",
        "-lMLXFFT",
        "-lMLXLinalg",
        "-lMLX",
        "-lmlxc",
        "-lmlx",
        "-lgguflib",
        "-lNumerics",
        "-lComplexModule",
        "-lRealModule",
        "-lswiftSwiftOnoneSupport",
        "-lpthread",
        "-ldl",
        "-lstdc++",
        "-lm",
        "-lblas",
        "-llapack",
        "-lopenblas"
      ] + prebuiltMLXExtraLinkFlags)
    ]
  : []

var products: [Product] = [
  .library(name: "MereRunExecution", targets: ["MereRunExecution"]),
  .library(name: "MereRunLagunaModel", targets: ["MereRunLagunaModel"]),
  .library(name: "MereRunH3Model", targets: ["MereRunH3Model"]),
  .library(name: "MereRunAudioModels", targets: ["MereRunAudioModels"]),
  .library(name: "MereRunContract", targets: ["MereRunContract"]),
  .library(name: "MereRunEvaluation", targets: ["MereRunEvaluation"]),
  .library(name: "MereRunRelayKit", targets: ["MereRunRelayKit"]),
  .library(name: "MereRunAdmission", targets: ["MereRunAdmission"]),
  .library(name: "MereRunResidency", targets: ["MereRunResidency"]),
  .library(name: "MereRunModelKit", targets: ["MereRunModelKit"]),
  .library(name: "MereRunTensor", targets: ["MereRunTensor"]),
  .library(name: "MereRunTextEncoder", targets: ["MereRunTextEncoder"]),
  .library(name: "MereRunImageModels", targets: ["MereRunImageModels"]),
  .library(name: "MereRunLTXModel", targets: ["MereRunLTXModel"]),
  .library(name: "MereRunGemmaModel", targets: ["MereRunGemmaModel"]),
  .library(name: "MereRunQwenModel", targets: ["MereRunQwenModel"]),
  .library(name: "MereRunDecode", targets: ["MereRunDecode"]),
  .library(name: "MereRunCore", targets: ["MereRunCore"]),
  .library(name: "MereRun3D", targets: ["MereRun3D"]),
  .library(name: "MereRunGeo", targets: ["MereRunGeo"]),
  .library(name: "MereRunMusic", targets: ["MereRunMusic"]),
  .library(name: "MereRunTextUtilities", targets: ["MereRunTextUtilities"]),
  .library(name: "MereRunVideo", targets: ["MereRunVideo"]),
  .library(name: "MereRunVision", targets: ["MereRunVision"]),
  .library(name: "MereRunKVCache", targets: ["MereRunKVCache"]),
  .library(name: "AudioParakeetModel", targets: ["AudioParakeetModel"]),
  .library(name: "AudioQwen3TTSModel", targets: ["AudioQwen3TTSModel"]),
  .library(name: "AudioQwen3ASRModel", targets: ["AudioQwen3ASRModel"]),
  .library(name: "AudioSortformer", targets: ["AudioSortformer"]),
  .library(name: "AudioCore", targets: ["AudioCore"]),
  .library(name: "AudioCodecs", targets: ["AudioCodecs"]),
  .library(name: "AudioSTT", targets: ["AudioSTT"]),
  .library(name: "AudioTTS", targets: ["AudioTTS"]),
  .executable(name: "mere.run", targets: ["MereRunCLI"])
]
if !isLinuxPackage {
  products.append(.executable(name: "mere.run.app", targets: ["MereRunApp"]))
}

var targets: [Target] = [
  .target(
    name: "MereRunCoreMLModel",
    path: "Sources/MereRunCoreMLModel",
    exclude: ["README.md", "LICENSE", "NOTICE"],
    linkerSettings: isLinuxPackage ? [] : [
      .linkedFramework("CoreML", .when(platforms: [.macOS])),
      .linkedFramework("Accelerate", .when(platforms: [.macOS])),
      .linkedFramework("AVFoundation", .when(platforms: [.macOS])),
      .linkedFramework("ImageIO", .when(platforms: [.macOS])),
      .linkedFramework("CoreGraphics", .when(platforms: [.macOS]))
    ]
  )
]
var mereRunCoreDependencies: [Target.Dependency] = mlxDependency("MLX")
mereRunCoreDependencies.append(contentsOf: mlxDependency("MLXFast"))
mereRunCoreDependencies.append(contentsOf: mlxDependency("MLXFFT"))
mereRunCoreDependencies.append(contentsOf: mlxDependency("MLXNN"))
mereRunCoreDependencies.append(contentsOf: mlxDependency("MLXOptimizers"))
mereRunCoreDependencies.append(contentsOf: mlxDependency("MLXRandom"))
mereRunCoreDependencies.append("MereRunAudioModels")
mereRunCoreDependencies.append("MereRunH3Model")
mereRunCoreDependencies.append("MereRunLagunaModel")
mereRunCoreDependencies.append("MereRunModelKit")
mereRunCoreDependencies.append("MereRunExecution")
// Shared video plans consume the public quality, output-mode, and variant enums.
mereRunCoreDependencies.append("MereRunContract")
mereRunCoreDependencies.append("MereRunEnvironment")
mereRunCoreDependencies.append("MereRunTensor")
mereRunCoreDependencies.append("MereRunTextEncoder")
mereRunCoreDependencies.append("MereRunLayaModel")
mereRunCoreDependencies.append("MereRunD1Model")
mereRunCoreDependencies.append("MereRunGLiNERModel")
mereRunCoreDependencies.append("MereRunImageModels")
mereRunCoreDependencies.append("MereRunKVCache")
mereRunCoreDependencies.append("MereRunDecode")
mereRunCoreDependencies.append("MereRunQwenModel")
mereRunCoreDependencies.append("MereRunKolibriModel")
mereRunCoreDependencies.append("MereRunFlintModel")
mereRunCoreDependencies.append("MereRunNemoChonkModel")
mereRunCoreDependencies.append("MereRunInkling2Model")
mereRunCoreDependencies.append("MereRunLFM3Model")
mereRunCoreDependencies.append("MereRunNemotronBoltModel")
mereRunCoreDependencies.append("MereRunGemmaModel")
mereRunCoreDependencies.append("MereRunLTXModel")
mereRunCoreDependencies.append("AudioCodecs")
mereRunCoreDependencies.append("AudioDrama3Model")
mereRunCoreDependencies.append("AudioHaruModel")
mereRunCoreDependencies.append("AudioSOVTranscribeModel")
mereRunCoreDependencies.append(.product(name: "Crypto", package: "swift-crypto"))
mereRunCoreDependencies.append(.product(name: "Transformers", package: "swift-transformers"))


if hasMediaIOTarget {
  targets.append(
    .target(
      name: "CMereRunJPEG",
      path: "Sources/CMereRunJPEG",
      exclude: ["README.md", "LICENSE.md", "README.ijg", "upstream.json", "libjpeg"],
      sources: ["decode.c", "compile"],
      publicHeadersPath: "include",
      cSettings: [.headerSearchPath("libjpeg"), .headerSearchPath("libjpeg/src")]
    )
  )
  products.append(.library(name: "MediaIO", targets: ["MediaIO"]))
  targets.append(
    .target(
      name: "MediaIO",
      dependencies: ["CMereRunJPEG"],
      path: "Sources/MediaIO",
      exclude: [
        "README.md"
      ],
      swiftSettings: commonSwiftSettings
    )
  )
  if packagePathExists("Sources/MediaIOSmoke/main.swift")
    || packageDirectoryContainsSwiftSources("Sources/MediaIOSmoke") {
    targets.append(
      .executableTarget(
        name: "MediaIOSmoke",
        dependencies: [
          "MediaIO"
        ],
        path: "Sources/MediaIOSmoke",
        swiftSettings: commonSwiftSettings
      )
    )
  }
  mereRunCoreDependencies.append("MediaIO")
}

if isLinuxPackage {
  if packagePathExists("Sources/llama/module.modulemap") {
    targets.append(
      .systemLibrary(
        name: "llama",
        path: "Sources/llama",
        pkgConfig: "llama"
      )
    )
    mereRunCoreDependencies.append(.target(name: "llama"))
  }
} else {
  targets.append(
    .binaryTarget(
      name: "llama",
      path: "vendor/llama.xcframework"
    )
  )
  // The iOS Studio runtime uses the native MLX chat and image paths. Keeping
  // llama.cpp macOS-only also avoids embedding unused platform slices in the
  // phone app.
  mereRunCoreDependencies.append(.target(name: "llama", condition: .when(platforms: [.macOS])))
}
targets.append(.target(name: "CMereRunMagenta", path: "Sources/CMereRunMagenta"))
if !isLinuxPackage {
  targets.append(
    .target(
      name: "COnnxRuntimeCoreML",
      dependencies: [
        .product(
          name: "CONNXRuntime",
          package: "swift-onnxruntime",
          condition: .when(platforms: [.macOS])
        )
      ],
      path: "Sources/COnnxRuntimeCoreML",
      publicHeadersPath: "include"
    )
  )
}

let linuxNativeLlamaLibraryPath = packagePath(".build/native/linux-\(hostArch)/llama/lib").path
let linuxNativeLinkerSettings: [LinkerSetting] = isLinuxPackage
  ? [.unsafeFlags([
      "-Xlinker", "-L\(linuxNativeLlamaLibraryPath)",
      "-Xlinker", "-rpath", "-Xlinker", linuxNativeLlamaLibraryPath,
      "-Xlinker", "-rpath", "-Xlinker", "$ORIGIN/lib"
    ])] + prebuiltMLXLinkerSettings
  : []

var mereRunCoreLinkerSettings: [LinkerSetting] = linuxNativeLinkerSettings
if !isLinuxPackage {
  mereRunCoreLinkerSettings.append(.linkedFramework("Metal"))
  mereRunCoreLinkerSettings.append(.linkedFramework("Vision"))
  mereRunCoreLinkerSettings.append(.linkedFramework("ImageIO"))
  mereRunCoreLinkerSettings.append(.linkedFramework("CoreVideo"))
  // IOKit does not exist on iOS.
  mereRunCoreLinkerSettings.append(.linkedFramework("IOKit", .when(platforms: [.macOS])))
}

var audioCodecsDependencies: [Target.Dependency] = ["MereRunEnvironment"] + mlxDependency("MLX")
if hasMediaIOTarget {
  audioCodecsDependencies.append("MediaIO")
}

var mereRunCoreTestDependencies: [Target.Dependency] = [
  "MereRunSheetSageModel",
  "AudioDrama3Model",
  "MereRunAdmission",
  "MereRunCoreMLModel",
  "MereRunLagunaModel",
  "MereRunH3Model",
  "MereRunAudioModels",
  "MereRunLTXModel",
  "MereRunGemmaModel",
  "MereRunQwenModel",
  "MereRunContract",
  "MereRunMLXTestSupport",
  "MereRunTensor",
  "MereRunTextEncoder",
  "MereRunLayaModel",
  "MereRunD1Model",
  "MereRunGLiNERModel",
  "MereRunImageModels",
  "MereRunCore",
  "MereRun3D",
  "MereRunMusic",
  "MereRunGeo",
  "MereRunVision",
  "MereRunTextUtilities",
  "MereRunVideo",
  "AudioCore",
  "AudioCodecs",
  "AudioSTT",
  "AudioQwen3ASRModel",
  "AudioQwen3TTSModel",
  "AudioParakeetModel",
  "AudioSortformer",
  "AudioTTS",
  .product(name: "Jinja", package: "swift-jinja"),
  .product(name: "Crypto", package: "swift-crypto")
]
if hasMediaIOTarget {
  mereRunCoreTestDependencies.append("MediaIO")
}

var audioRuntimeDependencies: [Target.Dependency] = [
  "MereRunCore",
  "MereRunExecution",
  "AudioCore",
  "AudioCodecs",
  .product(name: "Transformers", package: "swift-transformers")
]
audioRuntimeDependencies.append(contentsOf: mlxDependency("MLX"))
audioRuntimeDependencies.append(contentsOf: mlxDependency("MLXFast"))
audioRuntimeDependencies.append(contentsOf: mlxDependency("MLXNN"))
audioRuntimeDependencies.append(contentsOf: mlxDependency("MLXRandom"))

var mereRunCLIDependencies: [Target.Dependency] = [
  "AudioDialogDCNModel",
  "AudioFishRealtimeModel",
  "MereRunEnvironment",
  "MereRunExecution",
  "MereRunAdmission",
  "MereRunResidency",
  "MereRunContract",
  "MereRunEvaluation",
  "MereRunRelayKit",
  "MereRunCore",
  "MereRun3D",
  "MereRunMusic",
  "MereRunGeo",
  "MereRunVision",
  "MereRunTextUtilities",
  "MereRunVideo",
  "AudioCore",
  "AudioCodecs",
  "AudioSTT",
  "AudioTTS",
  .product(name: "ArgumentParser", package: "swift-argument-parser"),
  .product(name: "Crypto", package: "swift-crypto"),
  .product(name: "Hummingbird", package: "hummingbird")
]
if hasMediaIOTarget {
  mereRunCLIDependencies.append("MediaIO")
}
if !isLinuxPackage {
  mereRunCLIDependencies.append(.target(name: "MereRunMingModel", condition: .when(platforms: [.macOS])))
}

var mereRunAudioModelsDependencies: [Target.Dependency] = []
mereRunAudioModelsDependencies.append(contentsOf: mlxDependency("MLX"))
mereRunAudioModelsDependencies.append(contentsOf: mlxDependency("MLXFast"))
mereRunAudioModelsDependencies.append(contentsOf: mlxDependency("MLXNN"))
mereRunAudioModelsDependencies.append(contentsOf: mlxDependency("MLXRandom"))
targets.append(
  .target(
    name: "MereRunAudioModels",
    dependencies: mereRunAudioModelsDependencies,
    path: "Sources/MereRunAudioModels",
    exclude: ["README.md", "AuK/README.md"],
    swiftSettings: commonSwiftSettings
  )
)

targets.append(
  .target(
    name: "MereRunSheetSageModel",
    dependencies: mlxDependency("MLX") + mlxDependency("MLXFast") + mlxDependency("MLXNN"),
    path: "Sources/MereRunSheetSageModel",
    exclude: ["README.md"],
    swiftSettings: commonSwiftSettings
  )
)

targets.append(
  .testTarget(
    name: "SheetSage2RuntimeTests",
    dependencies: ["MereRunSheetSageModel", "MereRunMLXTestSupport"] + mlxDependency("MLX"),
    path: "Tests/SheetSage2RuntimeTests",
    resources: [.copy("Fixtures")],
    swiftSettings: commonSwiftSettings
  )
)

var mereRunH3ModelDependencies: [Target.Dependency] = ["MereRunTensor", "MereRunAudioModels"]
mereRunH3ModelDependencies.append(contentsOf: mlxDependency("MLX"))
mereRunH3ModelDependencies.append(contentsOf: mlxDependency("MLXFast"))
mereRunH3ModelDependencies.append(contentsOf: mlxDependency("MLXNN"))
mereRunH3ModelDependencies.append(contentsOf: mlxDependency("MLXRandom"))
targets.append(
  .target(
    name: "MereRunH3Model",
    dependencies: mereRunH3ModelDependencies,
    path: "Sources/MereRunH3Model",
    exclude: ["README.md"],
    swiftSettings: commonSwiftSettings
  )
)

targets.append(
  .target(
    name: "MereRunUnlimitedOCRModel",
    dependencies: mlxDependency("MLX") + mlxDependency("MLXFast") + mlxDependency("MLXNN"),
    path: "Sources/MereRunUnlimitedOCRModel",
    exclude: ["README.md"],
    swiftSettings: commonSwiftSettings,
    linkerSettings: prebuiltMLXLinkerSettings
  )
)
targets.append(
  .target(
    name: "MereRunUnlimitedSVGModel",
    dependencies: ["MereRunUnlimitedOCRModel", "MereRunKVCache"] + mlxDependency("MLX") + mlxDependency("MLXFast"),
    path: "Sources/MereRunUnlimitedSVGModel",
    exclude: ["README.md"],
    swiftSettings: commonSwiftSettings,
    linkerSettings: prebuiltMLXLinkerSettings
  )
)
targets.append(
  .testTarget(
    name: "UnlimitedOCRRuntimeTests",
    dependencies: ["MereRunUnlimitedOCRModel", "MereRunMLXTestSupport"] + mlxDependency("MLX") + mlxDependency("MLXFast"),
    path: "Tests/UnlimitedOCRRuntimeTests",
    exclude: ["Fixtures"],
    swiftSettings: commonSwiftSettings,
    linkerSettings: prebuiltMLXLinkerSettings
  )
)
targets.append(
  .target(
    name: "MereRunNemoChonkModel",
    dependencies: ["MereRunTensor"] + mlxDependency("MLX") + mlxDependency("MLXFast") + mlxDependency("MLXNN"),
    path: "Sources/MereRunNemoChonkModel",
    exclude: ["README.md"],
    swiftSettings: commonSwiftSettings
  )
)
targets.append(
  .testTarget(
    name: "NemoChonkRuntimeTests",
    dependencies: ["MereRunNemoChonkModel", "MereRunMLXTestSupport"] + mlxDependency("MLX") + mlxDependency("MLXNN"),
    path: "Tests/NemoChonkRuntimeTests",
    swiftSettings: commonSwiftSettings
  )
)

targets.append(
  .target(
    name: "MereRunFlintModel",
    dependencies: ["MereRunTensor"] + mlxDependency("MLX") + mlxDependency("MLXFast") + mlxDependency("MLXNN"),
    path: "Sources/MereRunFlintModel",
    exclude: ["README.md"],
    swiftSettings: commonSwiftSettings
  )
)
targets.append(
  .testTarget(
    name: "FlintRuntimeTests",
    dependencies: ["MereRunFlintModel", "MereRunMLXTestSupport"] + mlxDependency("MLX") + mlxDependency("MLXNN"),
    path: "Tests/FlintRuntimeTests",
    exclude: ["Fixtures"],
    swiftSettings: commonSwiftSettings
  )
)

targets.append(
  .target(
    name: "MereRunInkling2Model",
    dependencies: ["MereRunEnvironment"] + mlxDependency("MLX"),
    path: "Sources/MereRunInkling2Model",
    exclude: ["README.md"],
    swiftSettings: commonSwiftSettings
  )
)
targets.append(
  .testTarget(
    name: "Inkling2RuntimeTests",
    dependencies: ["MereRunInkling2Model", "MereRunMLXTestSupport"] + mlxDependency("MLX"),
    path: "Tests/Inkling2RuntimeTests",
    exclude: ["Fixtures"],
    swiftSettings: commonSwiftSettings
  )
)

targets.append(
  .target(
    name: "MereRunLFM3Model",
    dependencies: ["MereRunTensor", "MereRunDecode"] + mlxDependency("MLX"),
    path: "Sources/MereRunLFM3Model",
    exclude: ["README.md"],
    swiftSettings: commonSwiftSettings
  )
)
targets.append(
  .testTarget(
    name: "LFM3RuntimeTests",
    dependencies: [
      "MereRunLFM3Model", "MereRunMLXTestSupport", "MereRunDecode", "MereRunTensor",
      .product(name: "Crypto", package: "swift-crypto")
    ] + mlxDependency("MLX"),
    path: "Tests/LFM3RuntimeTests",
    swiftSettings: commonSwiftSettings,
    linkerSettings: linuxNativeLinkerSettings
  )
)

var mereRunLagunaModelDependencies: [Target.Dependency] = ["MereRunEnvironment", "MereRunTensor", "MereRunGemmaModel", "MereRunDecode"]
mereRunLagunaModelDependencies.append(contentsOf: mlxDependency("MLX"))
mereRunLagunaModelDependencies.append(contentsOf: mlxDependency("MLXFast"))
mereRunLagunaModelDependencies.append(contentsOf: mlxDependency("MLXNN"))
mereRunLagunaModelDependencies.append(contentsOf: mlxDependency("MLXRandom"))
targets.append(
  .target(
    name: "MereRunLagunaModel",
    dependencies: mereRunLagunaModelDependencies,
    path: "Sources/MereRunLagunaModel",
    exclude: ["README.md"],
    swiftSettings: commonSwiftSettings
  )
)

targets.append(
  .target(
    name: "MereRunLTXModel",
    dependencies: mlxDependency("MLX") + mlxDependency("MLXFast") + mlxDependency("MLXNN"),
    path: "Sources/MereRunLTXModel",
    exclude: ["README.md"],
    swiftSettings: commonSwiftSettings
  )
)

var mereRunGemmaModelDependencies: [Target.Dependency] = [
  .target(name: "MereRunEnvironment"), .target(name: "MereRunTensor"), .target(name: "MereRunDecode")
]
mereRunGemmaModelDependencies.append(contentsOf: mlxDependency("MLX"))
mereRunGemmaModelDependencies.append(contentsOf: mlxDependency("MLXFast"))
mereRunGemmaModelDependencies.append(contentsOf: mlxDependency("MLXNN"))
mereRunGemmaModelDependencies.append(contentsOf: mlxDependency("MLXRandom"))
targets.append(
  .target(
    name: "MereRunGemmaModel",
    dependencies: mereRunGemmaModelDependencies,
    path: "Sources/MereRunGemmaModel",
    exclude: ["README.md"],
    resources: [.copy("Kernels")],
    swiftSettings: commonSwiftSettings
  )
)

var mereRunQwenModelDependencies: [Target.Dependency] = [
  .target(name: "MereRunEnvironment"), .target(name: "MereRunTensor"), .target(name: "MereRunKVCache"),
  .target(name: "MereRunTextEncoder")
]
mereRunQwenModelDependencies.append(contentsOf: mlxDependency("MLX"))
mereRunQwenModelDependencies.append(contentsOf: mlxDependency("MLXFast"))
mereRunQwenModelDependencies.append(contentsOf: mlxDependency("MLXNN"))
mereRunQwenModelDependencies.append(contentsOf: mlxDependency("MLXRandom"))
targets.append(
  .target(
    name: "MereRunQwenModel",
    dependencies: mereRunQwenModelDependencies,
    path: "Sources/MereRunQwenModel",
    exclude: ["README.md", "NativeMetal/README.md"],
    swiftSettings: commonSwiftSettings
  )
)

targets.append(
  .target(
    name: "MereRunNemotronBoltModel",
    dependencies: ["MereRunTensor"] + mlxDependency("MLX") + mlxDependency("MLXFast") + mlxDependency("MLXNN"),
    path: "Sources/MereRunNemotronBoltModel",
    exclude: ["README.md", "LICENSE.ggml", "LICENSE.OpenMDW-1.1"],
    swiftSettings: commonSwiftSettings
  )
)
targets.append(
  .testTarget(
    name: "NemotronBoltRuntimeTests",
    dependencies: ["MereRunNemotronBoltModel", "MereRunMLXTestSupport"]
      + mlxDependency("MLX") + mlxDependency("MLXNN") + mlxDependency("MLXRandom"),
    path: "Tests/NemotronBoltRuntimeTests",
    resources: [.copy("Fixtures")],
    swiftSettings: commonSwiftSettings
  )
)

targets.append(
  .target(
    name: "MereRunKolibriModel",
    dependencies: ["MereRunTensor"] + mlxDependency("MLX") + mlxDependency("MLXFast") + mlxDependency("MLXNN"),
    path: "Sources/MereRunKolibriModel",
    exclude: ["README.md"],
    swiftSettings: commonSwiftSettings
  )
)
targets.append(
  .testTarget(
    name: "KolibriRuntimeTests",
    dependencies: ["MereRunKolibriModel", "MereRunTensor", "MereRunMLXTestSupport"]
      + mlxDependency("MLX") + mlxDependency("MLXNN"),
    path: "Tests/KolibriRuntimeTests",
    exclude: ["Fixtures"],
    swiftSettings: commonSwiftSettings
  )
)

targets.append(
  .target(
    name: "AudioHaruModel",
    dependencies: ["MereRunQwenModel", "MereRunKVCache"]
      + mlxDependency("MLX") + mlxDependency("MLXFast") + mlxDependency("MLXNN") + mlxDependency("MLXRandom"),
    path: "Sources/AudioHaruModel",
    exclude: ["README.md"],
    swiftSettings: commonSwiftSettings
  )
)
targets.append(
  .testTarget(
    name: "HaruRuntimeTests",
    dependencies: ["AudioHaruModel", "MereRunMLXTestSupport"]
      + mlxDependency("MLX") + mlxDependency("MLXNN"),
    path: "Tests/HaruRuntimeTests",
    resources: [.copy("Fixtures")],
    swiftSettings: commonSwiftSettings
  )
)

targets.append(
  .target(
    name: "AudioDialogDCNModel",
    dependencies: [
      .product(name: "Hub", package: "swift-transformers"),
      .product(name: "Tokenizers", package: "swift-transformers")
    ],
    path: "Sources/AudioDialogDCNModel",
    exclude: ["README.md"],
    swiftSettings: commonSwiftSettings
  )
)

targets.append(
  .target(
    name: "AudioFishRealtimeModel",
    dependencies: ["AudioCodecs", "AudioDrama3Model", "MereRunQwenModel",
                   .product(name: "Crypto", package: "swift-crypto"),
                   .product(name: "Tokenizers", package: "swift-transformers")]
      + mlxDependency("MLX") + mlxDependency("MLXFast") + mlxDependency("MLXNN"),
    path: "Sources/AudioFishRealtimeModel",
    exclude: ["README.md"],
    swiftSettings: commonSwiftSettings
  )
)

targets.append(
  .target(
    name: "AudioDrama3Model",
    dependencies: ["MereRunQwenModel", "MereRunKVCache", "MereRunTensor"]
      + mlxDependency("MLX") + mlxDependency("MLXFast") + mlxDependency("MLXNN") + mlxDependency("MLXRandom"),
    path: "Sources/AudioDrama3Model",
    exclude: ["README.md"],
    swiftSettings: commonSwiftSettings
  )
)
targets.append(
  .testTarget(
    name: "Drama3RuntimeTests",
    dependencies: ["AudioDrama3Model", "MereRunMLXTestSupport", "MereRunTensor"]
      + mlxDependency("MLX") + mlxDependency("MLXNN"),
    path: "Tests/Drama3RuntimeTests",
    exclude: ["Fixtures"],
    swiftSettings: commonSwiftSettings
  )
)

targets.append(
  .target(
    name: "MereRunDecode",
    dependencies: mlxDependency("MLX") + mlxDependency("MLXRandom"),
    path: "Sources/MereRunDecode",
    exclude: ["README.md"],
    swiftSettings: commonSwiftSettings
  )
)

targets.append(
  .target(
    name: "MereRunTensor",
    dependencies: [.target(name: "MereRunEnvironment"), .target(name: "MereRunModelKit")]
      + mlxDependency("MLX") + mlxDependency("MLXFast") + mlxDependency("MLXNN"),
    path: "Sources/MereRunTensor",
    exclude: ["README.md"],
    swiftSettings: commonSwiftSettings
  )
)

targets.append(
  .target(
    name: "MereRunD1Model",
    dependencies: mlxDependency("MLX") + mlxDependency("MLXFast") + mlxDependency("MLXNN"),
    path: "Sources/MereRunD1Model",
    exclude: ["README.md"],
    swiftSettings: commonSwiftSettings
  )
)

targets.append(
  .target(
    name: "MereRunLayaModel",
    dependencies: mlxDependency("MLX") + mlxDependency("MLXNN"),
    path: "Sources/MereRunLayaModel",
    exclude: ["README.md"],
    swiftSettings: commonSwiftSettings
  )
)

targets.append(
  .target(
    name: "MereRunGLiNERModel",
    dependencies: mlxDependency("MLX") + mlxDependency("MLXFast") + mlxDependency("MLXNN"),
    path: "Sources/MereRunGLiNERModel",
    exclude: ["README.md"],
    swiftSettings: commonSwiftSettings
  )
)

targets.append(
  .target(
    name: "MereRunTextEncoder",
    dependencies: [.target(name: "MereRunKVCache")]
      + mlxDependency("MLX") + mlxDependency("MLXFast") + mlxDependency("MLXNN"),
    path: "Sources/MereRunTextEncoder",
    exclude: ["README.md", "Vision/README.md"],
    swiftSettings: commonSwiftSettings
  )
)

targets.append(
  .target(
    name: "MereRunImageModels",
    dependencies: [.target(name: "MereRunEnvironment"), .target(name: "MereRunTensor")]
      + mlxDependency("MLX") + mlxDependency("MLXFast") + mlxDependency("MLXNN") + mlxDependency("MLXRandom"),
    path: "Sources/MereRunImageModels",
    exclude: [
      "README.md",
      "Flux2/Transformer/README.md",
      "Ideogram/README.md",
      "Idol/README.md",
      "QwenImage21/README.md",
      "ZImage/README.md",
      "ZImage/Transformer/README.md",
      "VAE/README.md"
    ],
    swiftSettings: commonSwiftSettings
  )
)

if !isLinuxPackage {
  targets.append(
    .target(
      name: "MereRunMingModel",
      dependencies: [
        .target(name: "MereRunQwenModel"),
        .target(name: "MereRunTextEncoder"),
        .product(name: "Hub", package: "swift-transformers"),
        .product(name: "Tokenizers", package: "swift-transformers")
      ] + mlxDependency("MLX") + mlxDependency("MLXFast") + mlxDependency("MLXNN") + mlxDependency("MLXRandom"),
      path: "Sources/MereRunMingModel",
      exclude: ["README.md"],
      swiftSettings: commonSwiftSettings
    )
  )
}

targets.append(
  .target(
    name: "AudioCohereASRModel",
    dependencies: ["MereRunKVCache"] + mlxDependency("MLX") + mlxDependency("MLXNN"),
    path: "Sources/AudioCohereASRModel",
    exclude: ["README.md"],
    swiftSettings: commonSwiftSettings
  )
)

targets.append(
  .target(
    name: "AudioParakeetModel",
    dependencies: mlxDependency("MLX") + mlxDependency("MLXFast") + mlxDependency("MLXNN"),
    path: "Sources/AudioParakeetModel",
    exclude: ["README.md"],
    swiftSettings: commonSwiftSettings
  )
)

targets.append(
  .target(
    name: "AudioQwen3TTSModel",
    dependencies: [.target(name: "MereRunKVCache")]
      + mlxDependency("MLX") + mlxDependency("MLXFast") + mlxDependency("MLXNN"),
    path: "Sources/AudioQwen3TTSModel",
    exclude: ["README.md"],
    swiftSettings: commonSwiftSettings
  )
)

targets.append(
  .target(
    name: "AudioPhononModel",
    dependencies: mlxDependency("MLX") + mlxDependency("MLXFast")
      + mlxDependency("MLXNN") + mlxDependency("MLXRandom"),
    path: "Sources/AudioPhononModel",
    exclude: ["README.md"],
    swiftSettings: commonSwiftSettings
  )
)
targets.append(
  .testTarget(
    name: "AudioPhononModelTests",
    dependencies: ["AudioPhononModel", "MereRunMLXTestSupport"],
    path: "Tests/AudioPhononModelTests",
    resources: [.copy("Fixtures")],
    swiftSettings: commonSwiftSettings
  )
)

targets.append(
  .target(
    name: "AudioBreezeTTSModel",
    dependencies: [.target(name: "MereRunKVCache"), .target(name: "AudioQwen3TTSModel"),
                   .target(name: "MereRunDecode"), .target(name: "MereRunTensor"),
                   .product(name: "Tokenizers", package: "swift-transformers")]
      + mlxDependency("MLX") + mlxDependency("MLXFast") + mlxDependency("MLXNN"),
    path: "Sources/AudioBreezeTTSModel",
    exclude: ["README.md"],
    swiftSettings: commonSwiftSettings
  )
)

targets.append(
  .target(
    name: "MereRunKVCache",
    dependencies: mlxDependency("MLX") + mlxDependency("MLXFast") + mlxDependency("MLXNN"),
    path: "Sources/MereRunKVCache",
    exclude: ["README.md"],
    swiftSettings: commonSwiftSettings
  )
)

targets.append(
  .target(
    name: "AudioWhistleModel",
    dependencies: mlxDependency("MLX") + mlxDependency("MLXFast"),
    path: "Sources/AudioWhistleModel",
    exclude: ["README.md"],
    resources: [.process("Resources")],
    swiftSettings: commonSwiftSettings
  )
)

targets.append(
  .target(
    name: "AudioSOVTranscribeModel",
    dependencies: ["MereRunGemmaModel"] + mlxDependency("MLX") + mlxDependency("MLXFast") + mlxDependency("MLXNN"),
    path: "Sources/AudioSOVTranscribeModel",
    exclude: ["README.md"],
    resources: [.copy("Kernels")],
    swiftSettings: commonSwiftSettings
  )
)

targets.append(
  .target(
    name: "AudioNemotronTranscribeModel",
    dependencies: ["AudioSortformer"] + mlxDependency("MLX") + mlxDependency("MLXFast") + mlxDependency("MLXNN"),
    path: "Sources/AudioNemotronTranscribeModel",
    exclude: ["README.md", "LICENSE.OpenMDW-1.1"],
    resources: [.process("Resources")],
    swiftSettings: commonSwiftSettings
  )
)

targets.append(
  .target(
    name: "AudioQwen3ASRModel",
    dependencies: [.target(name: "MereRunEnvironment"), .target(name: "MereRunKVCache")]
      + mlxDependency("MLX") + mlxDependency("MLXFast") + mlxDependency("MLXNN"),
    path: "Sources/AudioQwen3ASRModel",
    exclude: ["README.md"],
    swiftSettings: commonSwiftSettings
  )
)

targets.append(
  .target(
    name: "AudioSortformer",
    dependencies: [.target(name: "MereRunModelKit")]
      + mlxDependency("MLX") + mlxDependency("MLXNN"),
    path: "Sources/AudioSortformer",
    exclude: ["README.md"],
    swiftSettings: commonSwiftSettings
  )
)

targets.append(
  .target(
    name: "MereRunEnvironment",
    dependencies: [],
    path: "Sources/MereRunEnvironment",
    exclude: ["README.md"]
  )
)

targets.append(
  .target(
    name: "MereRunModelIDs",
    dependencies: [],
    path: "Sources/MereRunModelIDs"
  )
)

targets.append(
  .target(
    name: "MereRunContract",
    dependencies: ["MereRunModelIDs"],
    path: "Sources/MereRunContract",
    exclude: [
      "README.md"
    ]
  )
)

targets.append(
  .target(
    name: "MereRunEvaluation",
    dependencies: [
      .product(name: "Crypto", package: "swift-crypto")
    ],
    path: "Sources/MereRunEvaluation",
    exclude: [
      "README.md"
    ]
  )
)

targets.append(
  .target(
    name: "MereRunRelayKit",
    dependencies: [
      .product(name: "Crypto", package: "swift-crypto")
    ],
    path: "Sources/MereRunRelayKit",
    exclude: [
      "README.md"
    ]
  )
)

targets.append(
  .target(
    name: "MereRunResidency",
    dependencies: ["MereRunAdmission"],
    path: "Sources/MereRunResidency",
    exclude: ["README.md"]
  )
)

targets.append(
  .target(
    name: "MereRunAdmission",
    dependencies: [],
    path: "Sources/MereRunAdmission",
    exclude: ["README.md"]
  )
)

targets.append(
  .target(
    name: "MereRunModelKit",
    dependencies: ["MereRunModelIDs", .product(name: "Crypto", package: "swift-crypto")],
    path: "Sources/MereRunModelKit",
    exclude: ["README.md"]
  )
)

targets.append(
  .target(
    name: "MereRunCore",
    dependencies: mereRunCoreDependencies,
    path: "Sources/MereRunCore",
    exclude: [
      "ACEStep/README.md",
      "CodeGen/README.md",
      "Cosmos3/README.md",
      "Decode/README.md",
      "DeepseekV4Flash/README.md",
      "DiffusionGemma/README.md",
      "Flint/README.md",
      "Flux1/README.md",
      "Flux2Klein/README.md",
      "Flux3/README.md",
      "Gemma4/README.md",
      "HiDreamO1/README.md",
      "Ideogram4/README.md",
      "Inkling/README.md",
      "Inkling2/README.md",
      "Krea2/README.md",
      "LFM2/README.md",
      "LFM3/README.md",
      "LTX/README.md",
      "Laguna/README.md",
      "LoRA/README.md",
      "MLX/README.md",
      "Mirage/README.md",
      "MiniMaxH3/README.md",
      "MiniMaxH3Image/README.md",
      "MultimodalEmbeddings/README.md",
      "MuseGlimmer/README.md",
      "NemoChonk/README.md",
      "NemotronBolt/README.md",
      "NemotronH/README.md",
      "NemotronImage/README.md",
      "NemotronOmni/README.md",
      "Psi/README.md",
      "Q35/README.md",
      "Quantization/README.md",
      "QwenImage21/README.md",
      "QwenImageEdit/Model/Transformer/README.md",
      "QwenImageEdit/Model/VAE/README.md",
      "QwenImageEdit/README.md",
      "README.md",
      "DeFormer/README.md",
      "RoFormer/README.md",
      "SenseNovaU15/README.md",
      "Support/README.md",
      "VLM/README.md",
      "Woosh/README.md",
      "ZImageI2L/Model/README.md",
      "ZImageI2L/README.md",
      "ZImageTurbo/README.md",
      "ZImageTurbo/Tokenizer/README.md",
      "ZImageTurbo/Util/README.md"
    ],
    resources: [
      .process("Resources")
    ],
    swiftSettings: commonSwiftSettings,
    linkerSettings: mereRunCoreLinkerSettings
  )
)

var mereRun3DDependencies: [Target.Dependency] = ["MereRunCore"]
mereRun3DDependencies.append(contentsOf: mlxDependency("MLX"))
mereRun3DDependencies.append(contentsOf: mlxDependency("MLXFast"))
mereRun3DDependencies.append(contentsOf: mlxDependency("MLXNN"))
mereRun3DDependencies.append(contentsOf: mlxDependency("MLXRandom"))
mereRun3DDependencies.append(.product(name: "Crypto", package: "swift-crypto"))
if hasMediaIOTarget {
  mereRun3DDependencies.append("MediaIO")
}
var mereRun3DLinkerSettings: [LinkerSetting] = linuxNativeLinkerSettings
if !isLinuxPackage {
  mereRun3DLinkerSettings.append(.linkedFramework("Metal"))
  mereRun3DLinkerSettings.append(.linkedFramework("Vision"))
  mereRun3DLinkerSettings.append(.linkedFramework("ImageIO"))
  mereRun3DLinkerSettings.append(.linkedFramework("CoreVideo"))
}
targets.append(
  .target(
    name: "MereRun3D",
    dependencies: mereRun3DDependencies,
    path: "Sources/MereRun3D",
    exclude: [
      "README.md",
      "Asset3D/README.md",
      "DepthAnything3/README.md",
      "FLiTo/README.md",
      "Geometry/README.md",
      "Idol/README.md",
      "InstantMesh/README.md",
      "MarigoldV2/README.md",
      "Trellis2/README.md",
      "TripoSR/README.md",
      "VideoDepth/README.md",
      "VideoDepth/VDA/README.md",
      "VisionGeometry/MoGe2/README.md"
    ],
    swiftSettings: commonSwiftSettings,
    linkerSettings: mereRun3DLinkerSettings
  )
)

var mereRunMusicDependencies: [Target.Dependency] = [
  "MereRunCore",
  "MereRunExecution",
  "AudioCore",
  "AudioCodecs",
  "MereRunAudioModels",
  "MereRunSheetSageModel"
]
mereRunMusicDependencies.append(contentsOf: mlxDependency("MLX"))
mereRunMusicDependencies.append(contentsOf: mlxDependency("MLXFast"))
mereRunMusicDependencies.append(contentsOf: mlxDependency("MLXFFT"))
mereRunMusicDependencies.append(contentsOf: mlxDependency("MLXNN"))
mereRunMusicDependencies.append(contentsOf: mlxDependency("MLXOptimizers"))
mereRunMusicDependencies.append(contentsOf: mlxDependency("MLXRandom"))
mereRunMusicDependencies.append(.product(name: "Crypto", package: "swift-crypto"))
mereRunMusicDependencies.append(.product(name: "Transformers", package: "swift-transformers"))
if hasMediaIOTarget {
  mereRunMusicDependencies.append("MediaIO")
}
mereRunMusicDependencies.append(.target(name: "CMereRunMagenta", condition: .when(platforms: [.macOS])))
var mereRunMusicLinkerSettings: [LinkerSetting] = linuxNativeLinkerSettings
if !isLinuxPackage {
  mereRunMusicLinkerSettings.append(.linkedFramework("Metal"))
  mereRunMusicLinkerSettings.append(.linkedFramework("Accelerate"))
}
targets.append(
  .target(
    name: "MereRunMusic",
    dependencies: mereRunMusicDependencies,
    path: "Sources/MereRunMusic",
    exclude: [
      "README.md",
      "ACEMusic/README.md",
      "ACEStep/Model/README.md",
      "ACEStep/README.md",
      "ACEStep/VAE/README.md",
      "APBWE/README.md",
      "MMAudio/README.md",
      "MagentaRT2/README.md",
      "MagentaRT3/README.md",
      "MiniMaxMusic3/README.md",
      "MuScriptor/README.md",
      "DeFormer/README.md",
      "RoFormer/README.md",
      "UniverSR/README.md",
      "Woosh/README.md",
      "YuE2/README.md"
    ],
    swiftSettings: commonSwiftSettings,
    linkerSettings: mereRunMusicLinkerSettings
  )
)

var mereRunGeoDependencies: [Target.Dependency] = ["MereRunCore"]
mereRunGeoDependencies.append(contentsOf: mlxDependency("MLX"))
mereRunGeoDependencies.append(contentsOf: mlxDependency("MLXFast"))
mereRunGeoDependencies.append(contentsOf: mlxDependency("MLXNN"))
targets.append(
  .target(
    name: "MereRunGeo",
    dependencies: mereRunGeoDependencies,
    path: "Sources/MereRunGeo",
    exclude: [
      "OlmoEarth/README.md",
      "README.md",
      "TESSERA/README.md",
      "TerraMindFire/README.md",
      "TerraMindFlood/README.md"
    ],
    swiftSettings: commonSwiftSettings,
    linkerSettings: linuxNativeLinkerSettings
  )
)

var mereRunVisionDependencies: [Target.Dependency] = [
  "MereRunEnvironment",
  "MereRunCore",
  "MereRunDecode",
  "MereRunQwenModel",
  "MereRunUnlimitedOCRModel",
  "MereRunUnlimitedSVGModel"
]
mereRunVisionDependencies.append(contentsOf: mlxDependency("MLX"))
mereRunVisionDependencies.append(contentsOf: mlxDependency("MLXFast"))
mereRunVisionDependencies.append(contentsOf: mlxDependency("MLXNN"))
mereRunVisionDependencies.append(contentsOf: mlxDependency("MLXRandom"))
mereRunVisionDependencies.append(.product(name: "Crypto", package: "swift-crypto"))
mereRunVisionDependencies.append(.product(name: "Transformers", package: "swift-transformers"))
if hasMediaIOTarget {
  mereRunVisionDependencies.append("MediaIO")
}
if !isLinuxPackage {
  mereRunVisionDependencies.append(
    .product(
      name: "CONNXRuntime",
      package: "swift-onnxruntime",
      condition: .when(platforms: [.macOS])
    )
  )
  mereRunVisionDependencies.append(
    .target(name: "COnnxRuntimeCoreML", condition: .when(platforms: [.macOS]))
  )
}
var mereRunVisionLinkerSettings: [LinkerSetting] = linuxNativeLinkerSettings
if !isLinuxPackage {
  mereRunVisionLinkerSettings.append(.linkedFramework("Metal"))
  mereRunVisionLinkerSettings.append(.linkedFramework("Vision"))
  mereRunVisionLinkerSettings.append(.linkedFramework("ImageIO"))
  mereRunVisionLinkerSettings.append(.linkedFramework("CoreVideo"))
  mereRunVisionLinkerSettings.append(.linkedFramework("AVFoundation"))
}
targets.append(
  .target(
    name: "MereRunVision",
    dependencies: mereRunVisionDependencies,
    path: "Sources/MereRunVision",
    exclude: [
      "Clairic/README.md",
      "FaceAnalysis/README.md",
      "FalconPerception/README.md",
      "LightOnOCR/README.md",
      "OpticalFlow/README.md",
      "Pose/README.md",
      "README.md",
      "SAM3/README.md",
      "UnlimitedOCR/README.md",
      "UnlimitedSVG/README.md"
    ],
    swiftSettings: commonSwiftSettings,
    linkerSettings: mereRunVisionLinkerSettings
  )
)

var mereRunTextUtilitiesDependencies: [Target.Dependency] = [
  "MereRunCore",
  "AudioCodecs",
  "AudioQwen3ASRModel",
  "MereRunCoreMLModel",
  "MereRunD1Model",
  "MereRunGLiNERModel",
  "MereRunLayaModel",
  "MereRunQwenModel",
  "MereRunTensor"
]
mereRunTextUtilitiesDependencies.append(contentsOf: mlxDependency("MLX"))
mereRunTextUtilitiesDependencies.append(contentsOf: mlxDependency("MLXFast"))
mereRunTextUtilitiesDependencies.append(contentsOf: mlxDependency("MLXNN"))
mereRunTextUtilitiesDependencies.append(contentsOf: mlxDependency("MLXRandom"))
mereRunTextUtilitiesDependencies.append(.product(name: "Transformers", package: "swift-transformers"))
if hasMediaIOTarget {
  mereRunTextUtilitiesDependencies.append("MediaIO")
}
targets.append(
  .target(
    name: "MereRunTextUtilities",
    dependencies: mereRunTextUtilitiesDependencies,
    path: "Sources/MereRunTextUtilities",
    exclude: [
      "Clef/README.md",
      "D1/README.md",
      "Embeddings/README.md",
      "GLiNER/README.md",
      "Laya/README.md",
      "NemotronDecision/README.md",
      "PrivacyFilter/README.md",
      "README.md"
    ],
    swiftSettings: commonSwiftSettings,
    linkerSettings: linuxNativeLinkerSettings
  )
)

var mereRunVideoDependencies: [Target.Dependency] = [
  "MereRunEnvironment",
  "MereRunCore",
  "MereRunVision",
  "MereRunContract",
  "AudioCodecs"
]
mereRunVideoDependencies.append(contentsOf: mlxDependency("MLX"))
mereRunVideoDependencies.append(contentsOf: mlxDependency("MLXFast"))
mereRunVideoDependencies.append(contentsOf: mlxDependency("MLXNN"))
mereRunVideoDependencies.append(contentsOf: mlxDependency("MLXRandom"))
mereRunVideoDependencies.append(.product(name: "Transformers", package: "swift-transformers"))
if hasMediaIOTarget {
  mereRunVideoDependencies.append("MediaIO")
}
var mereRunVideoLinkerSettings: [LinkerSetting] = linuxNativeLinkerSettings
if !isLinuxPackage {
  mereRunVideoLinkerSettings.append(.linkedFramework("Metal"))
  mereRunVideoLinkerSettings.append(.linkedFramework("Accelerate"))
  mereRunVideoLinkerSettings.append(.linkedFramework("IOKit", .when(platforms: [.macOS])))
}
targets.append(
  .target(
    name: "MereRunVideo",
    dependencies: mereRunVideoDependencies,
    path: "Sources/MereRunVideo",
    exclude: [
      "Cosmos3/README.md",
      "LTX/README.md",
      "MiniMaxH3/README.md",
      "README.md",
      "SCAIL2/README.md",
      "Wan2/README.md"
    ],
    resources: [
      .process("Resources")
    ],
    swiftSettings: commonSwiftSettings,
    linkerSettings: mereRunVideoLinkerSettings
  )
)

targets.append(
  .target(
    name: "AudioCore",
    dependencies: ["MereRunExecution"],
    path: "Sources/AudioCore",
    exclude: [
      "README.md"
    ]
  )
)

targets.append(
  .target(
    name: "AudioCodecs",
    dependencies: audioCodecsDependencies,
    path: "Sources/AudioCodecs",
    exclude: [
      "README.md"
    ],
    swiftSettings: commonSwiftSettings
  )
)

targets.append(
  .target(
    name: "AudioSTT",
    dependencies: ["AudioCohereASRModel", "AudioSOVTranscribeModel", "MereRunEnvironment", .product(name: "Crypto", package: "swift-crypto")] + audioRuntimeDependencies + (hasMediaIOTarget ? ["MediaIO"] : []) + ["AudioNemotronTranscribeModel", "AudioQwen3ASRModel", "AudioSortformer", "AudioParakeetModel", "AudioWhistleModel"],
    path: "Sources/AudioSTT",
    exclude: [
      "README.md",
      "Parakeet/README.md",
      "Qwen3ASR/README.md",
      "SOVTranscribe/README.md",
      "Whistle/README.md"
    ],
    swiftSettings: commonSwiftSettings,
    linkerSettings: isLinuxPackage ? [] : [
      .linkedFramework("CoreML", .when(platforms: [.macOS, .iOS]))
    ]
  )
)

targets.append(
  .target(
    name: "AudioTTS",
    dependencies: audioRuntimeDependencies + ["MereRunEnvironment","AudioQwen3TTSModel", "AudioBreezeTTSModel", "AudioPhononModel", "AudioDrama3Model"],
    path: "Sources/AudioTTS",
    exclude: [
      "Qwen3TTS/README.md"
    ],
    swiftSettings: commonSwiftSettings
  )
)

targets.append(
  .executableTarget(
    name: "MereRunCLI",
    dependencies: mereRunCLIDependencies,
    path: "Sources/MereRunCLI",
    exclude: [
      "Commands/README.md",
      "Support/README.md"
    ],
    resources: [
      .process("Guides"),
      .copy("Resources/ACEMusicExamples.json"),
      .process("BenchmarkSuites"),
      .copy("VoiceRouting")
    ],
    swiftSettings: commonSwiftSettings,
    linkerSettings: linuxNativeLinkerSettings
  )
)

targets.append(
  .target(
    name: "MereRunMLXTestSupport",
    dependencies: mlxDependency("MLX"),
    path: "Tests/MereRunMLXTestSupport",
    swiftSettings: commonSwiftSettings
  )
)

targets.append(
  .testTarget(
    name: "DecodeRuntimeTests",
    dependencies: ["MereRunDecode", "MereRunKVCache", "MereRunMLXTestSupport"]
      + mlxDependency("MLXRandom"),
    path: "Tests/DecodeRuntimeTests",
    swiftSettings: commonSwiftSettings,
    linkerSettings: linuxNativeLinkerSettings
  )
)

var h3RuntimeTestsDependencies: [Target.Dependency] = ["MereRunH3Model", "MereRunAudioModels", "MereRunTensor", "MereRunMLXTestSupport"]
h3RuntimeTestsDependencies.append(contentsOf: mlxDependency("MLX"))
h3RuntimeTestsDependencies.append(contentsOf: mlxDependency("MLXFast"))
h3RuntimeTestsDependencies.append(contentsOf: mlxDependency("MLXNN"))
h3RuntimeTestsDependencies.append(contentsOf: mlxDependency("MLXRandom"))
targets.append(
  .testTarget(
    name: "H3RuntimeTests",
    dependencies: h3RuntimeTestsDependencies,
    path: "Tests/H3RuntimeTests",
    exclude: ["Fixtures"],
    swiftSettings: commonSwiftSettings,
    linkerSettings: linuxNativeLinkerSettings
  )
)

var lagunaRuntimeTestsDependencies: [Target.Dependency] = ["MereRunLagunaModel", "MereRunGemmaModel", "MereRunTensor", "MereRunDecode", "MereRunMLXTestSupport"]
lagunaRuntimeTestsDependencies.append(contentsOf: mlxDependency("MLX"))
lagunaRuntimeTestsDependencies.append(contentsOf: mlxDependency("MLXFast"))
lagunaRuntimeTestsDependencies.append(contentsOf: mlxDependency("MLXNN"))
lagunaRuntimeTestsDependencies.append(contentsOf: mlxDependency("MLXRandom"))
targets.append(
  .testTarget(
    name: "LagunaRuntimeTests",
    dependencies: lagunaRuntimeTestsDependencies,
    path: "Tests/LagunaRuntimeTests",
    swiftSettings: commonSwiftSettings,
    linkerSettings: linuxNativeLinkerSettings
  )
)

targets.append(
  .testTarget(
    name: "LTXRuntimeTests",
    dependencies: [.target(name: "MereRunLTXModel"), .target(name: "MereRunMLXTestSupport")]
      + mlxDependency("MLX") + mlxDependency("MLXNN") + mlxDependency("MLXRandom"),
    path: "Tests/LTXRuntimeTests",
    swiftSettings: commonSwiftSettings
  )
)

var gemmaRuntimeTestsDependencies: [Target.Dependency] = ["MereRunGemmaModel", "MereRunTensor", "MereRunDecode", "MereRunMLXTestSupport"]
gemmaRuntimeTestsDependencies.append(contentsOf: mlxDependency("MLX"))
gemmaRuntimeTestsDependencies.append(contentsOf: mlxDependency("MLXFast"))
gemmaRuntimeTestsDependencies.append(contentsOf: mlxDependency("MLXNN"))
gemmaRuntimeTestsDependencies.append(contentsOf: mlxDependency("MLXRandom"))
targets.append(
  .testTarget(
    name: "GemmaRuntimeTests",
    dependencies: gemmaRuntimeTestsDependencies,
    path: "Tests/GemmaRuntimeTests",
    swiftSettings: commonSwiftSettings
  )
)

targets.append(
  .testTarget(
    name: "QwenRuntimeTests",
    dependencies: ["MereRunQwenModel", "MereRunTensor", "MereRunKVCache", "MereRunMLXTestSupport"]
      + mlxDependency("MLXRandom"),
    path: "Tests/QwenRuntimeTests",
    swiftSettings: commonSwiftSettings,
    linkerSettings: linuxNativeLinkerSettings
  )
)

targets.append(
  .testTarget(
    name: "ImageRuntimeTests",
    dependencies: ["MereRunTensor", "MereRunTextEncoder", "MereRunImageModels", "MereRunMLXTestSupport"]
      + mlxDependency("MLXRandom"),
    path: "Tests/ImageRuntimeTests",
    exclude: ["Fixtures"],
    swiftSettings: commonSwiftSettings,
    linkerSettings: linuxNativeLinkerSettings
  )
)

targets.append(
  .testTarget(
    name: "SOVTranscribeRuntimeTests",
    dependencies: ["AudioSOVTranscribeModel", "MereRunGemmaModel", "MereRunMLXTestSupport"]
      + mlxDependency("MLX") + mlxDependency("MLXNN"),
    path: "Tests/SOVTranscribeRuntimeTests",
    resources: [.copy("Fixtures")],
    swiftSettings: commonSwiftSettings,
    linkerSettings: linuxNativeLinkerSettings
  )
)

targets.append(
  .testTarget(
    name: "SpeechRuntimeTests",
    dependencies: ["AudioQwen3ASRModel", "AudioQwen3TTSModel", "AudioParakeetModel", "AudioSortformer", "AudioWhistleModel", "MereRunKVCache", "MereRunMLXTestSupport"] + mlxDependency("MLXRandom"),
    path: "Tests/SpeechRuntimeTests",
    resources: [.copy("Fixtures")],
    swiftSettings: commonSwiftSettings,
    linkerSettings: linuxNativeLinkerSettings
  )
)

targets.append(
  .testTarget(
    name: "MereRunEnvironmentTests",
    dependencies: ["MereRunEnvironment"],
    path: "Tests/MereRunEnvironmentTests"
  )
)

targets.append(
  .testTarget(
    name: "MereRunContractTests",
    dependencies: ["MereRunContract"],
    path: "Tests/MereRunContractTests"
  )
)

targets.append(
  .testTarget(
    name: "MereRunEvaluationTests",
    dependencies: ["MereRunEvaluation"],
    path: "Tests/MereRunEvaluationTests",
    resources: [
      .copy("Fixtures")
    ]
  )
)

targets.append(
  .testTarget(
    name: "MereRunRelayKitTests",
    dependencies: ["MereRunRelayKit"],
    path: "Tests/MereRunRelayKitTests"
  )
)

targets.append(
  .testTarget(
    name: "AudioCoreTests",
    dependencies: ["AudioCore", "MereRunExecution"],
    path: "Tests/AudioCoreTests"
  )
)

targets.append(
  .testTarget(
    name: "MereRunResidencyTests",
    dependencies: ["MereRunResidency"],
    path: "Tests/MereRunResidencyTests"
  )
)

targets.append(
  .testTarget(
    name: "MereRunAdmissionTests",
    dependencies: ["MereRunAdmission"],
    path: "Tests/MereRunAdmissionTests"
  )
)

targets.append(
  .testTarget(
    name: "MereRunModelKitTests",
    dependencies: ["MereRunModelKit"],
    path: "Tests/MereRunModelKitTests"
  )
)

targets.append(
  .testTarget(
    name: "MereRunCoreTests",
    dependencies: mereRunCoreTestDependencies,
    path: "Tests/MereRunCoreTests",
    resources: [
      .copy("Fixtures")
    ],
    swiftSettings: commonSwiftSettings,
    linkerSettings: linuxNativeLinkerSettings
  )
)

targets.append(
  .testTarget(
    name: "MereRunCLITests",
    dependencies: ["AudioDialogDCNModel", "AudioFishRealtimeModel", "MereRunCLI", "MereRun3D", "MereRunMusic", "MereRunGeo", "MereRunVision", "MereRunTextUtilities", "MereRunVideo", "MereRunEvaluation", "MediaIO", "AudioCore", "MereRunMLXTestSupport"],
    path: "Tests/MereRunCLITests",
    resources: [
      .copy("Fixtures")
    ],
    swiftSettings: commonSwiftSettings,
    linkerSettings: linuxNativeLinkerSettings
  )
)

targets.append(
  .testTarget(
    name: "AudioTTSTests",
    dependencies: ["AudioTTS", "MereRunAdmission", "MereRunMLXTestSupport"],
    path: "Tests/AudioTTSTests",
    swiftSettings: commonSwiftSettings,
    linkerSettings: linuxNativeLinkerSettings
  )
)

if !isLinuxPackage {
  // The Studio is three targets: StudioKit is the SwiftUI-free model layer (CLI environment,
  // process runner, jobs, catalog, library, readiness), StudioUI is every view, and MereRunApp is
  // the executable shell that owns the scenes, the menus, Settings, and Sparkle. Cross-module
  // declarations use `package` so the split keeps the visibility the single target had without
  // widening any public API.
  targets.append(
    .target(
      name: "StudioKit",
      dependencies: ["MereRunContract"],
      path: "apps/macos/StudioKit",
      exclude: ["README.md"]
    )
  )
  targets.append(
    .target(
      name: "StudioUI",
      dependencies: ["StudioKit", "MereRunContract"],
      path: "apps/macos/StudioUI",
      exclude: ["README.md"],
      resources: [
        // Caveat (OFL 1.1) for the sidebar wordmark; registered at launch by MereRunTheme.Brand.
        .copy("Resources/Fonts")
      ],
      linkerSettings: [
        .linkedFramework("AVKit")
      ]
    )
  )
  // Test doubles shared by StudioKitTests and StudioUITests. Nothing that ships depends on it, so
  // the recording process runner stays out of the app binary.
  targets.append(
    .target(
      name: "StudioTestSupport",
      dependencies: ["StudioKit"],
      path: "apps/macos/StudioTestSupport"
    )
  )
  targets.append(
    .executableTarget(
      name: "MereRunApp",
      dependencies: [
        "StudioKit",
        "StudioUI",
        "MereRunContract",
        .product(name: "Sparkle", package: "Sparkle")
      ],
      path: "apps/macos/MereRunStudio",
      linkerSettings: [
        .unsafeFlags([
          "-Xlinker", "-rpath",
          "-Xlinker", "@loader_path/../Frameworks"
        ])
      ]
    )
  )
  targets.append(
    .testTarget(
      name: "StudioKitTests",
      dependencies: ["StudioKit", "StudioTestSupport", "MereRunContract"],
      path: "apps/macos/StudioKitTests",
      // Read from source with #filePath by CommandArgumentGoldenTests, not from the bundle.
      exclude: ["Fixtures"]
    )
  )
  targets.append(
    .testTarget(
      name: "StudioUITests",
      dependencies: ["StudioUI", "StudioKit", "StudioTestSupport", "MereRunContract"],
      path: "apps/macos/StudioUITests"
    )
  )
  targets.append(
    .testTarget(
      name: "MereRunAppTests",
      dependencies: ["MereRunApp", "MereRunContract"],
      path: "apps/macos/MereRunStudioTests"
    )
  )
}

var packageDependencies: [Package.Dependency] = (useLinuxPrebuiltMLX ? [] : [
  .package(
    url: "https://github.com/sawfwair/mlx-swift",
    revision: "c10dd6afe7d0923e2dfc9e8eeeeb6828b26b6fc9"
  )
]) + [
  .package(
    url: "https://github.com/huggingface/swift-transformers",
    from: "1.3.0"
  ),
  // Checkpoint templates use neighboring loop items and Python-compatible JSON.
  .package(url: "https://github.com/huggingface/swift-jinja.git", from: "2.5.0"),
  .package(url: "https://github.com/apple/swift-crypto.git", "4.0.0"..<"5.0.0"),
  .package(url: "https://github.com/apple/swift-argument-parser.git", from: "1.4.0"),
  // Hummingbird 2.27+ drops its Swift 6.1 manifest.
  .package(url: "https://github.com/hummingbird-project/hummingbird.git", "2.0.0"..<"2.27.0")
]
if !isLinuxPackage {
  packageDependencies.append(
    .package(url: "https://github.com/readdle/swift-onnxruntime.git", exact: "1.20.1")
  )
  packageDependencies.append(
    .package(url: "https://github.com/sparkle-project/Sparkle", exact: "2.9.5")
  )
}

targets.append(
  .target(
    name: "MereRunExecution",
    dependencies: [.product(name: "Crypto", package: "swift-crypto")],
    path: "Sources/MereRunExecution",
    exclude: ["README.md"]
  )
)

targets.append(
  .testTarget(
    name: "MereRunExecutionTests",
    dependencies: ["MereRunExecution"],
    path: "Tests/MereRunExecutionTests"
  )
)


targets.append(
  .testTarget(
    name: "NemotronTranscribeRuntimeTests",
    dependencies: ["AudioNemotronTranscribeModel", "MereRunMLXTestSupport"]
      + mlxDependency("MLX") + mlxDependency("MLXNN"),
    path: "Tests/NemotronTranscribeRuntimeTests",
    resources: [.copy("Fixtures")],
    swiftSettings: commonSwiftSettings,
    linkerSettings: linuxNativeLinkerSettings
  )
)

let package = Package(
  name: "MereRun",
  platforms: packagePlatforms,
  products: products,
  dependencies: packageDependencies,
  targets: targets
)
