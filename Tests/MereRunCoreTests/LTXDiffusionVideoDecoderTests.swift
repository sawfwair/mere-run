import Foundation
import MLX
import XCTest
@testable import MereRunCore
@testable import MereRunVideo
@testable import MereRunLTXModel

final class LTXDiffusionVideoDecoderTests: MereRunCoreTestCase {
    func testVideoLatentStatisticsRecognizeOfficialAndSplitCheckpointKeys() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        for prefix in ["", "vae.", "vae_decoder.", "vae_encoder."] {
            try MLX.save(arrays: [
                prefix + "per_channel_statistics.mean-of-means": MLXArray([Float(-0.25), 0.5]).asType(.bfloat16),
                prefix + "per_channel_statistics.std-of-means": MLXArray([Float(0.125), 0.25]).asType(.bfloat16),
            ], url: url)
            let stats = try loadLTXVideoLatentStatistics(weightsURL: url)
            XCTAssertEqual(try XCTUnwrap(stats.mean).asArray(Float.self), [-0.25, 0.5])
            XCTAssertEqual(try XCTUnwrap(stats.std).asArray(Float.self), [0.125, 0.25])
        }
    }

    func testInstalledStudioDecoderReplayDiffusion() throws {
        try replay(.diffusion)
    }

    func testInstalledStudioDecoderReplayConvolutional() throws {
        try replay(.convolutional)
    }

    private func replay(_ kind: LTXVideoDecoderKind) throws {
        let environment = ProcessInfo.processInfo.environment
        guard let root = environment["MERERUN_TEST_LTX25_ROOT"],
              let path = environment["MERERUN_TEST_LTX25_LATENTS"],
              Device.defaultDevice().deviceType == .gpu else {
            throw XCTSkip("Decoder replay requires installed LTX 2.5 weights, video latents and Metal.")
        }
        let resources = LTX25Resources(rootURL: URL(fileURLWithPath: root))
        let latents = try MLX.loadArray(url: URL(fileURLWithPath: path))
        guard latents.ndim == 5, latents.dim(0) == 1, latents.dim(1) == 128 else {
            return XCTFail("Expected [1, 128, frames, height, width], got \(latents.shape).")
        }
        let count = (latents.dim(2) - 1) * 8 + 1
        let height = latents.dim(3) * 32
        let width = latents.dim(4) * 32
        let decoded: MLXArray
        switch kind {
        case .convolutional:
            let decoder = try loadLTXVideoDecoder(
                weightsURL: resources.videoVAEURL, dtype: .bfloat16, sourceLayout: .pytorch
            )
            let tiling = selectDecodeTilingConfig(width: width, height: height, numFrames: count, fps: 24)
            decoded = decodeWithTilingRaw(
                decoder: decoder, latents: latents,
                spatialTileSizeInPixels: tiling?.spatialTileSizeInPixels,
                spatialOverlapInPixels: tiling?.spatialTileOverlapInPixels ?? 0,
                temporalTileSizeInFrames: tiling?.temporalTileSizeInFrames,
                temporalOverlapInFrames: tiling?.temporalTileOverlapInFrames ?? 0,
                spatialScale: 32, temporalScale: 8
            )
        case .diffusion:
            let decoder = try LTXDiffusionVideoDecoder.load(
                weightsURL: resources.diffusionVideoVAEURL, dtype: .bfloat16
            )
            decoded = try decoder.decode(sample: latents, seed: 10)
        }
        let frames = try postprocessDecodedVideo(decoded)
        XCTAssertEqual(frames.shape, [count, height, width, 3])
        saveLTXAVDebugArray(frames, suffix: "\(kind.rawValue)_frames")
        if let url = ltxAVDebugURL(suffix: kind.rawValue, fileExtension: "mp4") {
            try LTXVideoMP4Writer.writeMP4(frames: frames, fps: 24, to: url)
        }
    }

    func testOfficialFusedQKVMapsToNativeSplitProjections() {
        let weight = MLX.zeros([768, 256], dtype: .float32)
        let mappedWeight = mapLTXDiffusionVideoDecoderWeight(
            key: "decoder.diff_blocks.0.attn.qkv.weight",
            value: weight,
            dtype: .bfloat16
        )
        XCTAssertEqual(mappedWeight.map(\.0), [
            "diff_blocks.0.attn.to_q.weight",
            "diff_blocks.0.attn.to_k.weight",
            "diff_blocks.0.attn.to_v.weight",
        ])
        XCTAssertTrue(mappedWeight.allSatisfy { $0.1.shape == [256, 256] })
        XCTAssertTrue(mappedWeight.allSatisfy { $0.1.dtype == .bfloat16 })

        let bias = MLX.zeros([768], dtype: .float32)
        let mappedBias = mapLTXDiffusionVideoDecoderWeight(
            key: "decoder.diff_blocks.0.attn.qkv.bias",
            value: bias,
            dtype: .bfloat16
        )
        XCTAssertEqual(mappedBias.map(\.0), [
            "diff_blocks.0.attn.to_q.bias",
            "diff_blocks.0.attn.to_k.bias",
            "diff_blocks.0.attn.to_v.bias",
        ])
        XCTAssertTrue(mappedBias.allSatisfy { $0.1.shape == [256] })
    }

    func testOfficialNestedStageAndTimestepKeysMapToNativeModules() {
        let stage = mapLTXDiffusionVideoDecoderWeight(
            key: "decoder.det_stages.3.1.mlp.w_down.weight",
            value: MLX.zeros([512, 2_048]),
            dtype: .float32
        )
        XCTAssertEqual(stage.first?.0, "det_stages.3.blocks.1.mlp.w_down.weight")

        let first = mapLTXDiffusionVideoDecoderWeight(
            key: "decoder.t_embedder.mlp.0.weight",
            value: MLX.zeros([384, 256]),
            dtype: .float32
        )
        let second = mapLTXDiffusionVideoDecoderWeight(
            key: "decoder.t_embedder.mlp.2.weight",
            value: MLX.zeros([384, 384]),
            dtype: .float32
        )
        XCTAssertEqual(first.first?.0, "t_embedder.linear_1.weight")
        XCTAssertEqual(second.first?.0, "t_embedder.linear_2.weight")
        XCTAssertTrue(
            mapLTXDiffusionVideoDecoderWeight(
                key: "decoder.type_emb",
                value: MLX.zeros([128]),
                dtype: .float32
            ).isEmpty
        )
    }

    func testInstalledOfficialCheckpointMetadataCoversEveryNativeParameter() throws {
        guard let path = ProcessInfo.processInfo.environment["MERERUN_LTX25_DIFFVAE_WEIGHTS"] else {
            throw XCTSkip("Set MERERUN_LTX25_DIFFVAE_WEIGHTS for installed-checkpoint coverage.")
        }
        let metadata = try SafetensorsStreamingLoader.metadata(
            url: URL(fileURLWithPath: path).standardizedFileURL
        )
        var mapped: [String: [Int]] = [:]
        for (key, tensor) in metadata where key.hasPrefix("decoder.") {
            for target in ltxDiffusionVideoDecoderWeightTargets(key: key, shape: tensor.shape) {
                mapped[target.name] = target.shape
            }
        }
        var native = Dictionary(
            uniqueKeysWithValues: LTXDiffusionVideoDecoder().parameters().flattened().map {
                ($0.0, $0.1.shape)
            }
        )
        native.removeValue(forKey: "latentsMean")
        native.removeValue(forKey: "latentsStd")
        XCTAssertEqual(mapped, native)
    }
}
