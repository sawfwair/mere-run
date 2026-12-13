import Foundation
import MLX
import MLXFast
import MLXNN

public protocol ParakeetDecodingModel: AnyObject {
    var config: ParakeetModelConfig { get }
    var preferredWindowBatchSize: Int { get }
    func decode(_ mel: MLXArray) throws -> [ParakeetAlignedResult]
    func decode(
        _ mel: MLXArray,
        timings: inout ParakeetModelTimings
    ) throws -> [ParakeetAlignedResult]
    func decodeWindows(
        _ mels: [MLXArray],
        timings: inout ParakeetModelTimings
    ) throws -> [ParakeetAlignedResult]
    func encodeMultiLayer(
        _ mel: MLXArray,
        tapLayers: [Int],
        stopAtMaxTap: Bool
    ) throws -> ParakeetMultiLayerOutput
}

public extension ParakeetDecodingModel {
    var preferredWindowBatchSize: Int { 1 }

    func decode(
        _ mel: MLXArray,
        timings: inout ParakeetModelTimings
    ) throws -> [ParakeetAlignedResult] {
        let started = ParakeetMonotonicClock.now()
        let result = try decode(mel)
        timings.decoderSeconds += ParakeetMonotonicClock.seconds(since: started)
        return result
    }

    func decodeWindows(
        _ mels: [MLXArray],
        timings: inout ParakeetModelTimings
    ) throws -> [ParakeetAlignedResult] {
        try mels.map { mel in
            try decode(mel, timings: &timings).first
                ?? ParakeetAlignedResult(text: "", sentences: [])
        }
    }

    func encodeMultiLayer(
        _ mel: MLXArray,
        tapLayers: [Int] = ParakeetMelFrameStats.defaultTapLayers
    ) throws -> ParakeetMultiLayerOutput {
        try encodeMultiLayer(mel, tapLayers: tapLayers, stopAtMaxTap: false)
    }

    func encodeMultiLayer(
        _ mel: MLXArray,
        tapLayers: [Int] = ParakeetMelFrameStats.defaultTapLayers,
        stopAtMaxTap: Bool = false
    ) throws -> ParakeetMultiLayerOutput {
        throw ParakeetError.missingMLXEncoder
    }
}
