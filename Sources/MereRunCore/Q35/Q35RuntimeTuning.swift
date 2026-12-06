import Foundation
import MereRunEnvironment

/// Selects scheduling features qualified for each managed checkpoint family.
enum Q35RuntimeTuning {
    enum Feature: String, CaseIterable {
        case scopedCompilation = "MERERUN_Q35_SCOPED_COMPILE"
        case asynchronousDecode = "MERERUN_Q35_ASYNC_DECODE_BLOCKS"
        case pipelinedFallback = "MERERUN_Q35_MTP_PIPELINED_FALLBACK"
    }

    static func isEnabled(
        _ feature: Feature,
        modelID: String,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Bool {
        if let override = MereRunEnvironmentSwitch.value(feature.rawValue, environment: environment) {
            return override
        }
        // Shared activation graphs retain the first generator's MLX stream.
        // Keep later Small models on their own request streams as well.
        if feature == .scopedCompilation, Q35Resources.isBonsai2SmallModelId(modelID) {
            return true
        }
        if modelID == Q35Resources.qwen4ThirtyFiveB4BitModelId {
            return feature == .asynchronousDecode
        }
        return modelID == Q35Resources.q38TwentySevenB4BitModelId
            || modelID == Q35Resources.ornith35BMLX4BitModelId
    }
}
