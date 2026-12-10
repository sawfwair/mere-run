import Foundation

struct PackageManifest: Decodable {
    let targets: [Target]
    let products: [Product]

    struct Target: Decodable {
        let name: String
        let dependencies: [Dependency]
    }

    struct Product: Decodable {
        let name: String
        let targets: [String]
    }

    struct Dependency: Decodable {
        let name: String
        let isProduct: Bool

        enum CodingKeys: String, CodingKey {
            case byName, target, product
        }

        init(from decoder: Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            let key: CodingKeys
            if container.contains(.target) {
                key = .target
            } else if container.contains(.byName) {
                key = .byName
            } else {
                key = .product
            }
            var value = try container.nestedUnkeyedContainer(forKey: key)
            name = try value.decode(String.self)
            isProduct = key == .product
        }
    }
}

struct DependencyClosure {
    var local: Set<String> = []
    var products: Set<String> = []
}

func dependencyClosure(_ roots: [String], targets: [String: PackageManifest.Target]) -> DependencyClosure {
    var result = DependencyClosure()
    var pending = roots
    while let name = pending.popLast() {
        guard result.local.insert(name).inserted, let target = targets[name] else { continue }
        for dependency in target.dependencies {
            if dependency.isProduct {
                result.products.insert(dependency.name)
            } else {
                pending.append(dependency.name)
            }
        }
    }
    return result
}

func checkBoundary(_ manifest: PackageManifest) -> [String] {
    let targets = Dictionary(uniqueKeysWithValues: manifest.targets.map { ($0.name, $0) })
    let modelTargets: Set<String> = [
        "AudioQwen3ASRModel", "AudioQwen3TTSModel", "AudioParakeetModel", "AudioSortformer", "AudioWhistleModel"
    ]
    // Zero-dependency leaves every model runtime may read. `MereRunEnvironment` parses
    // `MERERUN_*` switches; it adds no further local or product dependencies.
    let sharedLeafTargets: Set<String> = ["MereRunEnvironment"]
    let supportTargets: Set<String> = Set(["MereRunKVCache", "MereRunModelKit"]).union(sharedLeafTargets)
    let allowedProducts: Set<String> = ["MLX", "MLXFast", "MLXNN", "MLXRandom", "Crypto"]
    let checked = modelTargets.union(["MereRunKVCache", "MereRunMLXTestSupport", "SpeechRuntimeTests"])
    var failures: [String] = []
    for leaf in sharedLeafTargets.sorted() {
        let closure = dependencyClosure([leaf], targets: targets)
        let extra = closure.local.subtracting([leaf]).union(closure.products)
        if targets[leaf] == nil {
            failures.append("Missing shared leaf target: \(leaf)")
        } else if !extra.isEmpty {
            failures.append("\(leaf) must stay dependency-free: " + extra.sorted().joined(separator: ", "))
        }
    }
    for root in checked.sorted() {
        guard targets[root] != nil else {
            failures.append("Missing speech boundary target: \(root)")
            continue
        }
        let closure = dependencyClosure([root], targets: targets)
        let allowedLocal = root == "SpeechRuntimeTests"
            ? modelTargets.union(supportTargets).union([root, "MereRunMLXTestSupport"])
            : supportTargets.union([root])
        let unexpectedLocal = closure.local.subtracting(allowedLocal)
        let unexpectedProducts = closure.products.subtracting(allowedProducts)
        if !unexpectedLocal.isEmpty || !unexpectedProducts.isEmpty {
            failures.append(
                "\(root) has unexpected dependencies: "
                    + unexpectedLocal.union(unexpectedProducts).sorted().joined(separator: ", ")
            )
        }
    }
    var runtimeBoundaries: [String: Set<String>] = [
        "AudioSOVTranscribeModel": ["MereRunGemmaModel", "MereRunTensor", "MereRunModelKit", "MereRunDecode"],
        "SOVTranscribeRuntimeTests": [
            "AudioSOVTranscribeModel", "MereRunGemmaModel", "MereRunTensor", "MereRunModelKit", "MereRunDecode", "MereRunMLXTestSupport"
        ],
        "AudioNemotronTranscribeModel": ["AudioSortformer", "MereRunModelKit"],
        "NemotronTranscribeRuntimeTests": [
            "AudioNemotronTranscribeModel", "AudioSortformer", "MereRunModelKit", "MereRunMLXTestSupport"
        ],
        "AudioDrama3Model": [
            "MereRunQwenModel", "MereRunTensor", "MereRunModelKit", "MereRunKVCache", "MereRunTextEncoder"
        ],
        "Drama3RuntimeTests": [
            "AudioDrama3Model", "MereRunQwenModel", "MereRunTensor", "MereRunModelKit", "MereRunKVCache",
            "MereRunTextEncoder", "MereRunMLXTestSupport"
        ],
        "MereRunDecode": [],
        "MereRunLTXModel": [],
        "MereRunAudioModels": [],
        "MereRunH3Model": ["MereRunTensor", "MereRunModelKit", "MereRunAudioModels"],
        "H3RuntimeTests": [
            "MereRunH3Model", "MereRunTensor", "MereRunModelKit", "MereRunAudioModels",
            "MereRunMLXTestSupport"
        ],
        "MereRunLagunaModel": [
            "MereRunGemmaModel", "MereRunTensor", "MereRunModelKit", "MereRunDecode"
        ],
        "LagunaRuntimeTests": [
            "MereRunLagunaModel", "MereRunGemmaModel", "MereRunTensor", "MereRunModelKit",
            "MereRunDecode", "MereRunMLXTestSupport"
        ],
        "LTXRuntimeTests": ["MereRunLTXModel", "MereRunMLXTestSupport"],
        "MereRunGemmaModel": ["MereRunTensor", "MereRunModelKit", "MereRunDecode"],
        "GemmaRuntimeTests": [
            "MereRunGemmaModel", "MereRunTensor", "MereRunModelKit", "MereRunDecode",
            "MereRunMLXTestSupport"
        ],
        "MereRunQwenModel": ["MereRunTensor", "MereRunModelKit", "MereRunKVCache", "MereRunTextEncoder"],
        "QwenRuntimeTests": [
            "MereRunQwenModel", "MereRunTensor", "MereRunModelKit", "MereRunKVCache",
            "MereRunTextEncoder", "MereRunMLXTestSupport"
        ],
        "DecodeRuntimeTests": ["MereRunDecode", "MereRunKVCache", "MereRunMLXTestSupport"],
        "MereRunTensor": ["MereRunModelKit"],
        "MereRunTextEncoder": ["MereRunKVCache"],
        "MereRunImageModels": ["MereRunTensor", "MereRunModelKit"],
        "ImageRuntimeTests": [
            "MereRunTensor", "MereRunModelKit", "MereRunTextEncoder",
            "MereRunKVCache", "MereRunImageModels", "MereRunMLXTestSupport"
        ]
    ]
    if targets["MereRunMingModel"] != nil {
        runtimeBoundaries["MereRunMingModel"] = [
            "MereRunQwenModel", "MereRunTextEncoder", "MereRunTensor", "MereRunModelKit", "MereRunKVCache"
        ]
    }
    for (root, allowedDependencies) in runtimeBoundaries.sorted(by: { $0.key < $1.key }) {
        guard targets[root] != nil else {
            failures.append("Missing runtime boundary target: \(root)")
            continue
        }
        let closure = dependencyClosure([root], targets: targets)
        let unexpectedLocal = closure.local.subtracting(allowedDependencies.union([root]).union(sharedLeafTargets))
        let runtimeProducts: Set<String> = switch root {
        case "MereRunDecode": ["MLX", "MLXRandom"]
        case "MereRunMingModel": allowedProducts.union(["Hub", "Tokenizers"])
        default: allowedProducts
        }
        let unexpectedProducts = closure.products.subtracting(runtimeProducts)
        if !unexpectedLocal.isEmpty || !unexpectedProducts.isEmpty {
            failures.append(
                "\(root) has unexpected dependencies: "
                    + unexpectedLocal.union(unexpectedProducts).sorted().joined(separator: ", ")
            )
        }
    }
    let portableBoundaries: [String: Set<String>] = [
        "MereRunExecution": [],
        "MereRunExecutionTests": ["MereRunExecution"],
        "AudioCore": ["MereRunExecution"],
        "AudioCoreTests": ["AudioCore", "MereRunExecution"]
    ]
    for (root, allowedDependencies) in portableBoundaries.sorted(by: { $0.key < $1.key }) {
        guard targets[root] != nil else {
            failures.append("Missing execution boundary target: \(root)")
            continue
        }
        let closure = dependencyClosure([root], targets: targets)
        let unexpected = closure.local.subtracting(allowedDependencies.union([root]))
            .union(closure.products.subtracting(["Crypto"]))
        if !unexpected.isEmpty {
            failures.append("\(root) has unexpected dependencies: " + unexpected.sorted().joined(separator: ", "))
        }
    }
    for product in manifest.products {
        let closure = dependencyClosure(product.targets, targets: targets)
        if closure.local.contains("MereRunMLXTestSupport") {
            failures.append("Shipped product \(product.name) depends on MLX test support.")
        }
    }
    return failures
}

let manifestURL = URL(fileURLWithPath: CommandLine.arguments[1])
let manifest = try JSONDecoder().decode(PackageManifest.self, from: Data(contentsOf: manifestURL))
let failures = checkBoundary(manifest)
if failures.isEmpty {
    print("Model dependency boundaries passed.")
} else {
    FileHandle.standardError.write(Data((failures.joined(separator: "\n") + "\n").utf8))
    exit(1)
}
