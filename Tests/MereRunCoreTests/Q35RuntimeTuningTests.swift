import XCTest
@testable import MereRunCore

final class Q35RuntimeTuningTests: XCTestCase {
    #if os(macOS) && arch(arm64)
    func testNativeMetalRequestRoutingAndFallbackBoundaries() {
        let base = ChatRequest(messages: [.init(role: .user, content: "Test")], maxTokens: 512,
                               temperature: 0, showThinking: true)
        XCTAssertTrue(Q35Generator.acceptsNativeText(base))
        XCTAssertTrue(Q35Generator.usesFastGreedyNativePath(
            base, sampling: Q35Sampling.generationConfig(for: base, promptTokenCount: 0)
        ))

        // Native Metal handles sampling, penalties, JSON, tools, logprobs, quantized KV,
        // local LoRA, cacheWarmOnly, and contexts up to 262,144 directly.
        let nativeHandled: [(inout ChatRequest) -> Void] = [
            { $0.temperature = 0.6 }, { $0.maxTokens = 8192 }, { $0.maxTokens = 131_072 },
            { $0.requiresJSON = true }, { $0.presencePenalty = 0.2 }, { $0.frequencyPenalty = 0.5 },
            { $0.repetitionPenalty = 1.1 }, { $0.logprobCapture = .tokens },
            { $0.kvCacheMode = .affine8 }, { $0.kvCacheMode = .affine4 },
            { $0.cacheWarmOnly = true }, { $0.lora = .local(path: "/tmp/adapter.safetensors", scale: 1.0) },
        ]
        for mutate in nativeHandled {
            var request = base
            mutate(&request)
            XCTAssertTrue(Q35Generator.acceptsNativeText(request))
            let sampling = Q35Sampling.generationConfig(for: request, promptTokenCount: 0)
            let expectsFastGreedy = request.temperature == 0 && !request.requiresJSON
                && !sampling.hasActivePenalties && !request.logprobCapture.isEnabled
            XCTAssertEqual(Q35Generator.usesFastGreedyNativePath(request, sampling: sampling), expectsFastGreedy)
        }

        // Only out-of-range budgets and unsupported polar2 KV fall back to MLX.
        let mlxFallbacks: [(inout ChatRequest) -> Void] = [
            { $0.maxTokens = 262_144 }, { $0.kvCacheMode = .polar2 },
        ]
        for mutate in mlxFallbacks {
            var request = base
            mutate(&request)
            XCTAssertFalse(Q35Generator.acceptsNativeText(request))
        }
    }

    func testNativeDFlash2CompanionResolution() throws {
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("qwen4-dflash2-res-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        // Absent managed dflash2 directory -> target-only (nil).
        XCTAssertNil(Q35Generator.resolveNativeDFlash2Root(
            modelRoot: tmp, configuredPath: nil, dflash2Enabled: true, environment: [:]
        ))

        // Managed dflash2 directory present -> selected with SHA-256 verification enabled.
        let managed = tmp.appendingPathComponent(Q35Resources.qwen4DFlash2ComponentPath, isDirectory: true)
        try FileManager.default.createDirectory(at: managed, withIntermediateDirectories: true)
        let resolvedManaged = Q35Generator.resolveNativeDFlash2Root(
            modelRoot: tmp, configuredPath: nil, dflash2Enabled: true, environment: [:]
        )
        XCTAssertEqual(resolvedManaged?.url.standardizedFileURL, managed.standardizedFileURL)
        XCTAssertEqual(resolvedManaged?.verifyChecksum, true)

        // Explicit env path takes priority over managed companion (no managed SHA pin override).
        let explicit = tmp.appendingPathComponent("custom-draft", isDirectory: true)
        let resolvedExplicit = Q35Generator.resolveNativeDFlash2Root(
            modelRoot: tmp, configuredPath: nil, dflash2Enabled: true,
            environment: ["MERERUN_QWEN4_NATIVE_DFLASH2_PATH": explicit.path]
        )
        XCTAssertEqual(resolvedExplicit?.url.standardizedFileURL, explicit.standardizedFileURL)
        XCTAssertEqual(resolvedExplicit?.verifyChecksum, false)

        // MERERUN_Q35_DFLASH2=0 disables DFlash2 completely.
        XCTAssertNil(Q35Generator.resolveNativeDFlash2Root(
            modelRoot: tmp, configuredPath: explicit.path, dflash2Enabled: true,
            environment: ["MERERUN_Q35_DFLASH2": "0"]
        ))
    }
    #endif

    func testQualifiedManagedQ4ModelsEnableAllSchedulingFeatures() {
        let qualified = [Q35Resources.q38TwentySevenB4BitModelId, Q35Resources.ornith35BMLX4BitModelId]
        let other = ["vision-chat-q38-27b", "text-agent-ornith-35b-mlx", "vision-chat-q38-flash-next-3bit", "custom-qwen"]
        for feature in Q35RuntimeTuning.Feature.allCases {
            for model in qualified {
                XCTAssertTrue(Q35RuntimeTuning.isEnabled(feature, modelID: model, environment: [:]))
            }
            for model in other {
                XCTAssertFalse(Q35RuntimeTuning.isEnabled(feature, modelID: model, environment: [:]))
            }
        }
    }

    func testBonsaiSmallDefaultsOnlyScopeCompilationAndRetainOverrides() {
        let models = [Q35Resources.bonsai2TwoBModelId, Q35Resources.bonsai2FourBModelId,
                      Q35Resources.bonsai2NineBModelId]
        for model in models {
            for feature in Q35RuntimeTuning.Feature.allCases {
                XCTAssertEqual(Q35RuntimeTuning.isEnabled(feature, modelID: model, environment: [:]),
                               feature == .scopedCompilation)
                XCTAssertFalse(Q35RuntimeTuning.isEnabled(feature, modelID: model,
                                                        environment: [feature.rawValue: "0"]))
                XCTAssertTrue(Q35RuntimeTuning.isEnabled(feature, modelID: model,
                                                       environment: [feature.rawValue: "1"]))
            }
        }
    }

    func testExplicitOverridesPreserveDiagnosticControlsForEveryFeature() {
        for feature in Q35RuntimeTuning.Feature.allCases {
            XCTAssertFalse(Q35RuntimeTuning.isEnabled(
                feature, modelID: Q35Resources.ornith35BMLX4BitModelId, environment: [feature.rawValue: "0"]
            ))
            XCTAssertTrue(Q35RuntimeTuning.isEnabled(
                feature, modelID: "custom-qwen", environment: [feature.rawValue: "1"]
            ))
        }
    }

    func testQwen4DefaultsToAsynchronousDecode() {
        let model = Q35Resources.qwen4ThirtyFiveB4BitModelId
        for feature in Q35RuntimeTuning.Feature.allCases {
            XCTAssertEqual(Q35RuntimeTuning.isEnabled(feature, modelID: model, environment: [:]),
                           feature == .asynchronousDecode)
        }
        XCTAssertFalse(Q35RuntimeTuning.isEnabled(.asynchronousDecode, modelID: model,
                                                environment: ["MERERUN_Q35_ASYNC_DECODE_BLOCKS": "0"]))
    }
}
