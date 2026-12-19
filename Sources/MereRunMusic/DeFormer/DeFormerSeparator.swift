import Foundation
import MereRunCore
@preconcurrency import MLX

struct DeFormerChunkPlan: Equatable, Sendable {
    let starts: [Int]
    let segmentSamples: Int
    let hopSamples: Int
    let paddedSampleCount: Int

    static func make(
        sampleCount: Int,
        segmentSamples: Int,
        overlapFraction: Double
    ) throws -> Self {
        guard overlapFraction >= 0.0, overlapFraction < 1.0, overlapFraction.isFinite else {
            throw DeFormerError.invalidOverlap(overlapFraction)
        }
        let paddedCount = max(sampleCount, segmentSamples)
        let hop = max(1, Int((Double(segmentSamples) * (1.0 - overlapFraction)).rounded()))
        var starts = Array(stride(from: 0, through: max(paddedCount - segmentSamples, 0), by: hop))
        if let last = starts.last, last + segmentSamples < paddedCount {
            starts.append(paddedCount - segmentSamples)
        }
        return Self(
            starts: starts,
            segmentSamples: segmentSamples,
            hopSamples: hop,
            paddedSampleCount: paddedCount
        )
    }

    static func overlapFraction(forOverlapCount overlap: Int, segmentSamples: Int) throws -> Double {
        guard overlap > 0, segmentSamples.isMultiple(of: overlap) else {
            throw DeFormerError.invalidOverlap(Double(overlap))
        }
        return 1.0 - 1.0 / Double(overlap)
    }
}

public final class DeFormerSeparator {
    public typealias ProgressHandler = @Sendable (_ completedChunks: Int, _ totalChunks: Int) -> Void

    public let checkpoint: DeFormerCheckpoint
    public let dtype: DType
    private let model: DeFormerModel

    public init(checkpoint: DeFormerCheckpoint, dtype: DType, model: DeFormerModel) {
        self.checkpoint = checkpoint
        self.dtype = dtype
        self.model = model
    }

    public static func load(
        resources: DeFormerResources,
        dtype: DType = .bfloat16
    ) throws -> DeFormerSeparator {
        let checkpoint = try resources.resolve()
        let model = try DeFormerModel.load(checkpoint: checkpoint, dtype: dtype)
        return DeFormerSeparator(checkpoint: checkpoint, dtype: dtype, model: model)
    }

    public static func load(
        checkpoint: DeFormerCheckpoint,
        dtype: DType = .bfloat16
    ) throws -> DeFormerSeparator {
        let model = try DeFormerModel.load(checkpoint: checkpoint, dtype: dtype)
        return DeFormerSeparator(checkpoint: checkpoint, dtype: dtype, model: model)
    }

    public func separate(
        interleavedSamples: [Float],
        sampleRate: Int,
        channels: Int,
        overlapCount: Int? = nil,
        stems requestedStems: [String]? = nil,
        progress: ProgressHandler? = nil
    ) throws -> RoFormerSeparationResult {
        let resolvedCount = overlapCount ?? checkpoint.configuration.defaultOverlap
        let fraction = try DeFormerChunkPlan.overlapFraction(
            forOverlapCount: resolvedCount,
            segmentSamples: checkpoint.configuration.segmentSamples
        )
        return try separate(
            interleavedSamples: interleavedSamples,
            sampleRate: sampleRate,
            channels: channels,
            overlapFraction: fraction,
            stems: requestedStems,
            progress: progress
        )
    }

    public func separate(
        interleavedSamples: [Float],
        sampleRate: Int,
        channels: Int,
        overlapFraction: Double,
        stems requestedStems: [String]? = nil,
        progress: ProgressHandler? = nil
    ) throws -> RoFormerSeparationResult {
        let configuration = checkpoint.configuration
        guard sampleRate == configuration.sampleRate, channels == configuration.audioChannels else {
            throw DeFormerError.unsupportedAudio(sampleRate: sampleRate, channels: channels)
        }
        guard !interleavedSamples.isEmpty, interleavedSamples.count.isMultiple(of: channels) else {
            throw DeFormerError.invalidAudioBuffer
        }
        let stemNames = requestedStems ?? configuration.sources
        for name in stemNames where !configuration.sources.contains(name) {
            throw DeFormerError.unknownStem(name)
        }

        let started = ContinuousClock.now
        let frameCount = interleavedSamples.count / channels
        let plan = try DeFormerChunkPlan.make(
            sampleCount: frameCount,
            segmentSamples: configuration.segmentSamples,
            overlapFraction: overlapFraction
        )
        let original = RoFormerSeparator.deinterleave(interleavedSamples, channels: channels)
        let paddedChannels: [[Float]]
        if plan.paddedSampleCount > frameCount {
            let padZeros = [Float](repeating: 0, count: plan.paddedSampleCount - frameCount)
            paddedChannels = original.map { $0 + padZeros }
        } else {
            paddedChannels = original
        }

        let seg = configuration.segmentSamples
        let numSlots = configuration.numSlots
        let window = DeFormerDSP.flooredPeriodicHannWindow(length: seg, floor: 1e-2)
        var accumulated = Array(
            repeating: Array(
                repeating: [Float](repeating: 0, count: plan.paddedSampleCount),
                count: channels
            ),
            count: numSlots
        )
        var weightSum = [Float](repeating: 0, count: plan.paddedSampleCount)

        for (chunkIndex, start) in plan.starts.enumerated() {
            var chunkData = [Float](repeating: 0, count: channels * seg)
            for channel in 0..<channels {
                let source = paddedChannels[channel]
                for offset in 0..<seg {
                    chunkData[channel * seg + offset] = source[start + offset]
                }
            }
            let input = MLXArray(chunkData).reshaped(1, channels, seg)
            let output = model(input, computeDType: dtype)[0].asType(.float32)
            MLX.eval(output)
            let separated = output.asArray(Float.self)

            for offset in 0..<seg {
                let destination = start + offset
                let weight = window[offset]
                weightSum[destination] += weight
                for stem in 0..<numSlots {
                    for channel in 0..<channels {
                        let valueIndex = stem * channels * seg + channel * seg + offset
                        let value = separated[valueIndex]
                        accumulated[stem][channel][destination] += (value.isFinite ? value : 0) * weight
                    }
                }
            }
            MLX.Memory.clearCache()
            progress?(chunkIndex + 1, plan.starts.count)
        }

        for stem in 0..<numSlots {
            for channel in 0..<channels {
                for index in 0..<frameCount {
                    accumulated[stem][channel][index] /= max(weightSum[index], 1e-8)
                }
            }
        }

        let stems: [RoFormerStemResult] = stemNames.compactMap { name in
            guard let slotIndex = configuration.sources.firstIndex(of: name) else { return nil }
            let cropped = accumulated[slotIndex].map { Array($0.prefix(frameCount)) }
            return RoFormerStemResult(name: name, samples: RoFormerSeparator.interleave(cropped))
        }

        let elapsed = started.duration(to: .now)
        return RoFormerSeparationResult(
            stems: stems,
            sampleRate: sampleRate,
            channels: channels,
            frameCount: frameCount,
            chunkCount: plan.starts.count,
            elapsedSeconds: Double(elapsed.components.seconds)
                + Double(elapsed.components.attoseconds) / 1e18
        )
    }
}
