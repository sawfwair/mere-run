import XCTest
@testable import MereRunCore

final class Q35RuntimeTuningTests: XCTestCase {
    #if os(macOS) && arch(arm64)
    func testNativeMetalDoesNotOverrideSamplingOrRequestFeatures() {
        let base = ChatRequest(messages: [.init(role: .user, content: "Test")], maxTokens: 512,
                               temperature: 0, showThinking: true)
        XCTAssertTrue(Q35Generator.acceptsNativeText(base))
        let variants: [(inout ChatRequest) -> Void] = [
            { $0.temperature = 0.2 }, { $0.maxTokens = 2048 }, { $0.noRepeatNgramSize = 2 },
            { $0.requiresJSON = true }, { $0.presencePenalty = 0.2 }, { $0.frequencyPenalty = 0.5 },
            { $0.kvCacheMode = .affine8 }, { $0.cacheWarmOnly = true }, { $0.repetitionPenalty = 1.1 },
        ]
        for mutate in variants {
            var request = base
            mutate(&request)
            XCTAssertFalse(Q35Generator.acceptsNativeText(request))
        }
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
