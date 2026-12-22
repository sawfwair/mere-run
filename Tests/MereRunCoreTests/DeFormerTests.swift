import Foundation
@testable import MereRunCore
@testable import MereRunMusic
import MLX
import XCTest

final class DeFormerTests: MereRunCoreTestCase {
    func testProfileConfigurationsAndLatentGeometryMatchUpstream() throws {
        let small = DeFormerModelProfile.small.configuration
        try small.validate()
        XCTAssertEqual(small.sampleRate, 44_100)
        XCTAssertEqual(small.audioChannels, 2)
        XCTAssertEqual(small.segmentSamples, 176_400)
        XCTAssertEqual(small.stftPadding, 752)
        XCTAssertEqual(small.dims, [4, 256, 512])
        XCTAssertEqual(small.slotWidth, 512)
        XCTAssertEqual(small.numDeMixLayers, 6)
        XCTAssertEqual(small.sources, DeFormerConfiguration.defaultSources)
        XCTAssertEqual(small.sources.count, 12)
        XCTAssertEqual(small.latentShape.time, 174)

        let level0Sizes = DeFormerConfiguration.bandSizes(numFreq: 2_049, ratios: small.bandRatios)
        XCTAssertEqual(level0Sizes, [359, 803, 887])
        XCTAssertEqual(DeFormerConfiguration.bandPadding(numBins: 359, stride: 1, kernel: 3).before, 1)
        XCTAssertEqual(DeFormerConfiguration.bandPadding(numBins: 359, stride: 1, kernel: 3).after, 1)
        XCTAssertEqual(DeFormerConfiguration.bandPadding(numBins: 803, stride: 4, kernel: 4).before, 0)
        XCTAssertEqual(DeFormerConfiguration.bandPadding(numBins: 803, stride: 4, kernel: 4).after, 1)

        XCTAssertEqual(try DeFormerConfiguration.pickNumHeads(dim: 256), 4)
        XCTAssertEqual(try DeFormerConfiguration.pickNumHeads(dim: 512), 8)
        XCTAssertEqual(try DeFormerConfiguration.pickNumHeads(dim: 768), 12)
        XCTAssertEqual(try DeFormerConfiguration.pickNumHeads(dim: 240), 4)
        XCTAssertEqual(try DeFormerConfiguration.pickNumHeads(dim: 480), 8)
        XCTAssertEqual(try DeFormerConfiguration.pickNumHeads(dim: 896), 14)
        XCTAssertEqual(try DeFormerConfiguration.pickNumHeads(dim: 960), 15)
    }

    func testNativeParameterInventoriesMatchAllReleasedCheckpoints() throws {
        for profile in [DeFormerModelProfile.small, .medium, .paper] {
            let model = try DeFormerModel(configuration: profile.configuration)
            let parameters = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
            XCTAssertEqual(parameters.count, profile.expectedTensorCount, "profile=\(profile.rawValue)")
            let scalarCount = parameters.values.reduce(0) { $0 + $1.shape.reduce(1, *) }
            XCTAssertEqual(scalarCount, profile.expectedScalarCount, "profile=\(profile.rawValue)")
        }

        let smallModel = try DeFormerModel(configuration: DeFormerModelProfile.small.configuration)
        let params = Dictionary(uniqueKeysWithValues: smallModel.parameters().flattened())
        XCTAssertEqual(params["encoder.0.band_convs.0.weight"]?.shape, [256, 3, 1, 4])
        XCTAssertEqual(params["encoder.0.band_mixers.0.layers.0.expand.weight"]?.shape, [128, 3, 256])
        XCTAssertEqual(params["encoder.0.band_mixers.0.layers.0.depthwise.weight"]?.shape, [64, 3, 1])
        XCTAssertEqual(params["bottleneck.embed"]?.shape, [12, 1, 1, 512])
        XCTAssertEqual(params["bottleneck.expand.weight"]?.shape, [6_144, 512])
        XCTAssertEqual(params["bottleneck.blocks.0.time_attn.attn.q_norm.scale"]?.shape, [64])
        XCTAssertEqual(params["fusions.0.proj.weight"]?.shape, [512, 1_024])
        XCTAssertEqual(params["upsamplers.0.band_convs.0.weight"]?.shape, [256, 3, 1, 512])
        XCTAssertEqual(params["upsamplers.1.slots.0.band_convs.2.weight"]?.shape, [4, 16, 1, 256])
    }

    func testSTFTAndISTFTRoundTrip() {
        let sampleCount = 128
        let left = (0..<sampleCount).map { sin(Float($0) * 0.17) + 0.25 * cos(Float($0) * 0.41) }
        let right = (0..<sampleCount).map { cos(Float($0) * 0.11) * 0.6 }
        let audio = MLXArray(left + right).reshaped(1, 2, sampleCount)
        let spec = DeFormerDSP.stft(audio, nfft: 32, hopSize: 8)
        XCTAssertEqual(spec.shape, [1, 17, 17, 4])
        let reconstructed = DeFormerDSP.istft(
            spec,
            batch: 1,
            channels: 2,
            nfft: 32,
            hopSize: 8,
            outputLength: sampleCount
        )[0, 0]
        MLX.eval(reconstructed)
        let values = reconstructed.asArray(Float.self)
        XCTAssertEqual(values.count, left.count + right.count)
        let maxError = zip(values, left + right).map { abs($0 - $1) }.max() ?? 1
        XCTAssertLessThan(maxError, 1e-4)
    }

    func testChunkPlanAndFlooredHannMatchUpstreamSeparator() throws {
        let shortPlan = try DeFormerChunkPlan.make(
            sampleCount: 44_100,
            segmentSamples: 176_400,
            overlapFraction: 0.5
        )
        XCTAssertEqual(shortPlan.paddedSampleCount, 176_400)
        XCTAssertEqual(shortPlan.starts, [0])

        let longPlan = try DeFormerChunkPlan.make(
            sampleCount: 400_000,
            segmentSamples: 176_400,
            overlapFraction: 0.5
        )
        XCTAssertEqual(longPlan.hopSamples, 88_200)
        XCTAssertEqual(longPlan.starts, [0, 88_200, 176_400, 223_600])

        let window = DeFormerDSP.flooredPeriodicHannWindow(length: 16, floor: 1e-2)
        XCTAssertEqual(window.count, 16)
        XCTAssertEqual(window[0], 1e-2, accuracy: 1e-6)
        XCTAssertEqual(window[8], 1.0, accuracy: 1e-6)
    }

    func testTinySyntheticDeFormerForwardAndOverlapAdd() throws {
        let config = DeFormerConfiguration(
            sources: ["drums", "bass", "vocals"],
            sampleRate: 44_100,
            audioChannels: 2,
            segmentSamples: 64,
            dims: [4, 16, 16],
            nfft: 32,
            hopSize: 8,
            bandRatios: [0.3, 0.35, 0.35],
            bandStrides: [1, 2, 2],
            bandKernels: [3, 2, 2],
            bandDepths: [1, 1, 1],
            bandCompress: [2, 2, 2],
            convKernel: 3,
            slotWidth: 16,
            numDeMixLayers: 1,
            mlpRatio: 2.0
        )
        let model = try DeFormerModel(configuration: config)
        let checkpoint = DeFormerCheckpoint(
            profile: nil,
            rootURL: FileManager.default.temporaryDirectory,
            weightsURL: FileManager.default.temporaryDirectory.appendingPathComponent("tiny.pt"),
            licenseURL: nil,
            readmeURL: nil,
            configuration: config,
            weightsSHA256Verified: false
        )
        let separator = DeFormerSeparator(checkpoint: checkpoint, dtype: .float32, model: model)
        let interleaved = (0..<(100 * 2)).map { sin(Float($0) * 0.05) * 0.25 }
        let result = try separator.separate(
            interleavedSamples: interleaved,
            sampleRate: 44_100,
            channels: 2,
            overlapCount: 2
        )
        XCTAssertEqual(result.frameCount, 100)
        XCTAssertEqual(result.chunkCount, 3)
        XCTAssertEqual(result.stems.map(\.name), ["drums", "bass", "vocals"])
        for stem in result.stems {
            XCTAssertEqual(stem.samples.count, 200)
            XCTAssertTrue(stem.samples.allSatisfy(\.isFinite))
        }

        let subset = try separator.separate(
            interleavedSamples: interleaved,
            sampleRate: 44_100,
            channels: 2,
            overlapCount: 2,
            stems: ["vocals"]
        )
        XCTAssertEqual(subset.stems.map(\.name), ["vocals"])
    }

    func testManagedCatalogPinsDeFormerSnapshots() throws {
        for profile in DeFormerModelProfile.allCases {
            let spec = try XCTUnwrap(ManagedModelCatalog.spec(for: profile.modelID))
            XCTAssertEqual(spec.category, .music)
            XCTAssertEqual(spec.validationKind, .deformer)
            XCTAssertEqual(spec.upstreamRepoId, DeFormerResources.repository)
            XCTAssertEqual(spec.upstreamRevision, DeFormerResources.revision)
            XCTAssertNotNil(spec.usageRestriction)
            XCTAssertFalse(spec.runtimeAutoDownloadAllowed)
            XCTAssertEqual(spec.defaultCLICommands, ["music separate"])
            XCTAssertEqual(spec.hubFallback?.revision, DeFormerResources.revision)
            XCTAssertEqual(
                spec.hubFallback?.patterns,
                ["LICENSE", "README.md", "checksums.sha256", profile.checkpointFilename]
            )
        }
    }

    func testPinnedDeFormerSCheckpointParityWhenFixtureIsAvailable() throws {
        let path = ProcessInfo.processInfo.environment["MERERUN_TEST_DEFORMER_S_PT"] ?? ""
        try XCTSkipIf(
            path.isEmpty || !FileManager.default.fileExists(atPath: path),
            "Set MERERUN_TEST_DEFORMER_S_PT to a local deformer_s.pt checkpoint."
        )
        let checkpoint = try DeFormerResources.resolveLocalCheckpoint(at: URL(fileURLWithPath: path))
        XCTAssertEqual(checkpoint.profile, .small)
        let model = try DeFormerModel.load(checkpoint: checkpoint, dtype: .float32)

        let seg = checkpoint.configuration.segmentSamples
        let left = (0..<seg).map { sin(Float($0) * 0.031) * 0.3 }
        let right = (0..<seg).map { cos(Float($0) * 0.019) * 0.3 }
        let input = MLXArray(left + right).reshaped(1, 2, seg)
        let stems = model(input, computeDType: .float32)
        MLX.eval(stems)
        XCTAssertEqual(stems.shape, [1, 12, 2, seg])
        let flat = stems.asArray(Float.self)
        XCTAssertTrue(flat.allSatisfy(\.isFinite))
        let maxAbs = flat.reduce(Float(0)) { max($0, abs($1)) }
        XCTAssertGreaterThan(maxAbs, 0.01)

        let refPath = ProcessInfo.processInfo.environment["MERERUN_TEST_DEFORMER_S_REF"] ?? ""
        if !refPath.isEmpty, FileManager.default.fileExists(atPath: refPath) {
            let refData = try Data(contentsOf: URL(fileURLWithPath: refPath))
            let reference = refData.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
            XCTAssertEqual(reference.count, flat.count)
            var maxDiff: Float = 0
            var sqErr: Double = 0
            var sqRef: Double = 0
            for idx in 0..<flat.count {
                let diff = abs(flat[idx] - reference[idx])
                if diff > maxDiff { maxDiff = diff }
                sqErr += Double(diff) * Double(diff)
                sqRef += Double(reference[idx]) * Double(reference[idx])
            }
            let snrDB = 10.0 * log10(sqRef / max(sqErr, 1e-20))
            XCTAssertLessThan(maxDiff, 1e-3, "FP32 max diff vs PyTorch exceeded 1e-3: \(maxDiff)")
            XCTAssertGreaterThan(snrDB, 80.0, "FP32 SNR vs PyTorch too low: \(snrDB) dB")

            for (label, reducedDType, minSNR) in [("bf16", DType.bfloat16, 25.0), ("fp16", DType.float16, 40.0)] {
                let reducedModel = try DeFormerModel.load(checkpoint: checkpoint, dtype: reducedDType)
                let reducedOut = reducedModel(input, computeDType: reducedDType)
                MLX.eval(reducedOut)
                let reducedFlat = reducedOut.asArray(Float.self)
                XCTAssertTrue(reducedFlat.allSatisfy(\.isFinite), "\(label) output contained non-finite values")
                var rSqErr: Double = 0
                for idx in 0..<reducedFlat.count {
                    let diff = Double(reducedFlat[idx] - reference[idx])
                    rSqErr += diff * diff
                }
                let rSNR = 10.0 * log10(sqRef / max(rSqErr, 1e-20))
                XCTAssertGreaterThan(rSNR, minSNR, "\(label) SNR vs PyTorch FP32 too low: \(rSNR) dB")
            }
        }
    }
}
