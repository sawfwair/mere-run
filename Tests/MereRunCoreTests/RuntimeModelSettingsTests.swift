import Foundation
import XCTest
@testable import MereRunCore

final class RuntimeModelSettingsTests: XCTestCase {
    func testLegacySettingsApplyToBothSpellingsWithoutOverwritingNewSettings() throws {
        let root = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let store = RuntimeModelSettingsStore(url: root.appendingPathComponent("settings.json"))
        let old = "text-chat-gemma4-turbo"
        let id = ManagedModelID.gemma4Turbo.rawValue
        let previous = RuntimeModelSettings(alias: "assistant", pinned: true)
        var document = RuntimeModelSettingsDocument(models: [old: previous])
        let original = try JSONEncoder().encode(document)
        try original.write(to: store.url)
        XCTAssertEqual(try store.settings(for: id), previous)
        XCTAssertEqual(try store.settings(for: old), previous)
        XCTAssertEqual(try store.resolveModelID(aliasOrID: "assistant", defaultModelID: "other"), id)
        XCTAssertEqual(try Data(contentsOf: store.url), original)

        let current = RuntimeModelSettings(alias: "current")
        document.models[id] = current
        try JSONEncoder().encode(document).write(to: store.url)
        XCTAssertEqual(try store.load().models, [id: current])
        try store.writeSettings(RuntimeModelSettings(), for: old)
        XCTAssertTrue(try store.load().models.isEmpty)
    }

    func testSettingsRoundTripAndAliasResolution() throws {
        let root = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let store = RuntimeModelSettingsStore(modelsDir: root)
        let settings = RuntimeModelSettings(
            alias: "chat-default",
            pinned: true,
            ttlSeconds: 600,
            maxContextTokens: 8192,
            maxTokens: 512,
            temperature: 0.4,
            topP: 0.8,
            minP: 0.05,
            engineOverride: .textChatGemma4,
            kvCacheMode: .auto
        )

        try store.writeSettings(settings, for: Gemma4Resources.defaultModelId)
        let loaded = try store.settings(for: Gemma4Resources.defaultModelId)

        XCTAssertEqual(loaded.alias, "chat-default")
        XCTAssertTrue(loaded.pinned)
        XCTAssertEqual(loaded.ttlSeconds, 600)
        XCTAssertEqual(loaded.maxContextTokens, 8192)
        XCTAssertEqual(loaded.maxTokens, 512)
        XCTAssertEqual(loaded.temperature, 0.4)
        XCTAssertEqual(loaded.topP, 0.8)
        XCTAssertEqual(loaded.minP, 0.05)
        XCTAssertEqual(loaded.engineOverride, .textChatGemma4)
        XCTAssertEqual(loaded.kvCacheMode, .auto)
        XCTAssertEqual(
            try store.resolveModelID(aliasOrID: "chat-default", defaultModelID: "fallback"),
            Gemma4Resources.defaultModelId
        )
    }

    func testSettingsRejectUnsupportedAndIncompatibleEngine() throws {
        let root = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let store = RuntimeModelSettingsStore(modelsDir: root)

        XCTAssertThrowsError(
            try store.writeSettings(
                RuntimeModelSettings(engineOverride: .textChatQ36),
                for: Gemma4Resources.defaultModelId
            )
        ) { error in
            XCTAssertTrue(error.localizedDescription.contains("not compatible"))
        }

        XCTAssertThrowsError(
            try store.writeSettings(RuntimeModelSettings(alias: "image"), for: "image-zimage-nano")
        ) { error in
            XCTAssertTrue(error.localizedDescription.contains("sidecar models support only"))
        }
    }

    func testSettingsRejectInvalidMinP() throws {
        let root = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let store = RuntimeModelSettingsStore(modelsDir: root)

        XCTAssertThrowsError(
            try store.writeSettings(
                RuntimeModelSettings(minP: 1.01),
                for: Gemma4Resources.defaultModelId
            )
        ) { error in
            XCTAssertTrue(error.localizedDescription.contains("minP"))
        }
    }

    func testSidecarSettingsAllowOnlyResidencyControls() throws {
        let root = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let store = RuntimeModelSettingsStore(modelsDir: root)

        try store.writeSettings(
            RuntimeModelSettings(pinned: true, ttlSeconds: 45),
            for: "image-zimage-nano"
        )
        try store.writeSettings(
            RuntimeModelSettings(pinned: true, ttlSeconds: 90),
            for: Qwen3EmbeddingCatalog.modelId
        )
        let settings = try store.settings(for: "image-zimage-nano")
        let embeddingSettings = try store.settings(for: Qwen3EmbeddingCatalog.modelId)

        XCTAssertTrue(settings.pinned)
        XCTAssertEqual(settings.ttlSeconds, 45)
        XCTAssertTrue(try XCTUnwrap(ManagedModelCatalog.spec(for: "image-zimage-nano"))
            .supportsRuntimeResidencySettings)
        XCTAssertTrue(embeddingSettings.pinned)
        XCTAssertEqual(embeddingSettings.ttlSeconds, 90)
        XCTAssertTrue(try XCTUnwrap(ManagedModelCatalog.spec(for: Qwen3EmbeddingCatalog.modelId))
            .supportsRuntimeResidencySettings)
    }

    func testSettingsRejectGemmaKVModeForNonGemmaModel() throws {
        let root = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let store = RuntimeModelSettingsStore(modelsDir: root)

        XCTAssertThrowsError(
            try store.writeSettings(RuntimeModelSettings(kvCacheMode: .polar2), for: Q35Resources.defaultModelId)
        ) { error in
            let expected = RuntimeModelSettingsError.incompatibleKVCacheMode(
                modelID: Q35Resources.defaultModelId,
                requested: .polar2,
                expectedEngine: .textChatGemma4
            )
            XCTAssertEqual(
                error as? RuntimeModelSettingsError,
                expected
            )
            XCTAssertEqual(
                error.localizedDescription,
                "KV cache mode 'polar2' is not compatible with model "
                    + "'\(Q35Resources.defaultModelId)' (expected \(RuntimeServingEngine.textChatGemma4.rawValue))."
            )
        }
    }

    func testAffineEightReportsAllCompatibleEngines() throws {
        let root = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let store = RuntimeModelSettingsStore(modelsDir: root)

        XCTAssertThrowsError(
            try store.writeSettings(
                RuntimeModelSettings(kvCacheMode: .affine8),
                for: CodeGenResources.defaultModelId
            )
        ) { error in
            let reason = "KV cache mode 'affine8' is not compatible with model "
                + "'\(CodeGenResources.defaultModelId)' (supported engines: "
                + [
                    RuntimeServingEngine.textChatGemma4,
                    .textChatQ36,
                    .textChatLFM2,
                ].map(\.rawValue).joined(separator: ", ")
                + ")"
            XCTAssertEqual(
                error as? RuntimeModelSettingsError,
                .invalidValue(reason)
            )
            XCTAssertEqual(
                error.localizedDescription,
                "Invalid runtime setting: \(reason)."
            )
        }
    }

    func testAffineEightKVModeIsAcceptedByNativeAttentionEngines() throws {
        let root = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let store = RuntimeModelSettingsStore(modelsDir: root)

        for modelID in [
            Gemma4Resources.defaultModelId,
            Q35Resources.defaultModelId,
            LFM2Resources.defaultModelId,
        ] {
            try store.writeSettings(RuntimeModelSettings(kvCacheMode: .affine8), for: modelID)
            XCTAssertEqual(try store.settings(for: modelID).kvCacheMode, .affine8)
        }
    }

    func testAffineFourKVModeIsAcceptedByNativeAttentionEngines() throws {
        let root = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let store = RuntimeModelSettingsStore(modelsDir: root)

        for modelID in [
            Gemma4Resources.defaultModelId,
            Q35Resources.bonsai27B1BitModelId,
            Q35Resources.bonsai27B2BitModelId,
            LFM2Resources.defaultModelId,
        ] {
            try store.writeSettings(RuntimeModelSettings(kvCacheMode: .affine4), for: modelID)
            XCTAssertEqual(try store.settings(for: modelID).kvCacheMode, .affine4)
        }
    }

    func testAffineFourMapsToUniformGemmaQuantization() {
        let fallback = Gemma4KVCacheQuantization(bits: nil, scheme: .uniform, groupSize: 64, quantizedStart: 128)
        let resolved = RuntimeKVCacheMode.affine4.gemma4Quantization(
            fallback: fallback,
            promptTokenCount: 10
        )
        XCTAssertEqual(resolved.scheme, .uniform)
        XCTAssertEqual(resolved.bits, 4)
        XCTAssertEqual(resolved.groupSize, 64)
        XCTAssertEqual(resolved.quantizedStart, 0)
    }


    func testGemmaAffineEightMapsToUniformQuantization() {
        let fallback = Gemma4KVCacheQuantization(bits: nil, scheme: .uniform, groupSize: 64, quantizedStart: 128)
        let resolved = RuntimeKVCacheMode.affine8.gemma4Quantization(
            fallback: fallback,
            promptTokenCount: 10
        )
        XCTAssertEqual(resolved.scheme, .uniform)
        XCTAssertEqual(resolved.bits, 8)
        XCTAssertEqual(resolved.groupSize, 64)
        XCTAssertEqual(resolved.quantizedStart, 0)
    }

    func testAffineEightUsesAdditiveDowngradeSafeSettingsKey() throws {
        let document = RuntimeModelSettingsDocument(models: [
            Q35Resources.defaultModelId: RuntimeModelSettings(kvCacheMode: .affine8),
        ])
        let data = try JSONEncoder().encode(document)
        let object = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        let models = try XCTUnwrap(object["models"] as? [String: Any])
        let settings = try XCTUnwrap(models[Q35Resources.defaultModelId] as? [String: Any])

        XCTAssertEqual(settings["kvCacheModeV2"] as? String, "affine8")
        XCTAssertNil(settings["kvCacheMode"])
        XCTAssertEqual(
            try JSONDecoder().decode(RuntimeModelSettingsDocument.self, from: data)
                .models[Q35Resources.defaultModelId]?.kvCacheMode,
            .affine8
        )
        XCTAssertNil(
            try JSONDecoder().decode(LegacyRuntimeModelSettingsDocument.self, from: data)
                .models[Q35Resources.defaultModelId]?.kvCacheMode
        )
    }

    func testQ36DefaultRuntimeEngineAcceptsLegacyQ35Alias() throws {
        let root = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let store = RuntimeModelSettingsStore(modelsDir: root)
        let spec = try XCTUnwrap(ManagedModelCatalog.spec(for: Q35Resources.defaultModelId))

        XCTAssertEqual(spec.defaultRuntimeServingEngine, .textChatQ36)

        try store.writeSettings(
            RuntimeModelSettings(engineOverride: .textChatQ35),
            for: Q35Resources.defaultModelId
        )
        let settings = try store.settings(for: Q35Resources.defaultModelId)

        XCTAssertEqual(settings.engineOverride, .textChatQ35)
        XCTAssertTrue(settings.engineOverride?.isCompatible(with: .textChatQ36) == true)
    }

    func testGemmaAutoKVModeUsesPolarOnlyPastPromptThreshold() {
        let fallback = Gemma4KVCacheQuantization(
            bits: Gemma4Resources.defaultTurboKVBits,
            scheme: Gemma4Resources.defaultTurboKVQuantizationScheme,
            groupSize: Gemma4Resources.defaultKVGroupSize,
            quantizedStart: Gemma4Resources.defaultTurboQuantizedKVStart
        )

        let short = RuntimeKVCacheMode.auto.gemma4Quantization(
            fallback: fallback,
            promptTokenCount: RuntimeKVCacheMode.gemma4AutoPolarPromptTokenThreshold - 1
        )
        XCTAssertEqual(short.scheme, .turboquant)
        XCTAssertEqual(short.bits, Gemma4Resources.defaultTurboKVBits)

        let long = RuntimeKVCacheMode.auto.gemma4Quantization(
            fallback: fallback,
            promptTokenCount: RuntimeKVCacheMode.gemma4AutoPolarPromptTokenThreshold
        )
        XCTAssertEqual(long.scheme, .polar)
        XCTAssertEqual(long.bits, 2)
        XCTAssertEqual(long.quantizedStart, 0)
    }

    private func makeTemporaryDirectory() throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("mere-run-runtime-settings-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }
}

private enum LegacyRuntimeKVCacheMode: String, Decodable {
    case `default`
    case polar2
    case auto
}

private struct LegacyRuntimeModelSettings: Decodable {
    let kvCacheMode: LegacyRuntimeKVCacheMode?
}

private struct LegacyRuntimeModelSettingsDocument: Decodable {
    let models: [String: LegacyRuntimeModelSettings]
}
