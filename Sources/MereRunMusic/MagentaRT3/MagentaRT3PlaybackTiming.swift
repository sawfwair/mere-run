import Foundation

struct MagentaRT3PlaybackTiming {
    static let primeFrames = 6_144
    static let frameSeconds = Double(MagentaRT3.frameSamples) / Double(MagentaRT3.sampleRate)
    // Eight frames of anticipation, less capture and the two codec frames.
    static let liveLead = 5 * frameSeconds

    let roundTrip: Double

    func startTime(capturedThrough: Double) -> Double {
        capturedThrough + max(0, Self.liveLead - roundTrip)
    }

    static func canStart(queuedFrames: Int, finishing: Bool) -> Bool {
        queuedFrames >= primeFrames || (finishing && queuedFrames > 0)
    }

    static func p95(_ samples: [Double]) -> Double? {
        guard !samples.isEmpty else { return nil }
        return samples.sorted()[Int(Double(samples.count - 1) * 0.95)]
    }
}

enum MagentaRT3CalibrationSignal {
    static let sampleRate = Double(MagentaRT3.sampleRate)
    static let pulse: [Float] = (0..<384).map { index in
        let progress = Double(index) / 383
        let seconds = Double(index) / sampleRate
        let phase = 2 * Double.pi * seconds * (1_200 + 2_200 * progress)
        return Float(0.1 * sin(phase) * pow(sin(Double.pi * progress), 2))
    }

    static func detect(in samples: [Float]) -> Int? {
        guard samples.count >= pulse.count else { return nil }
        let pulseEnergy = pulse.reduce(Float(0)) { $0 + $1 * $1 }
        var best: Float = 0
        var matches = [Float]()
        matches.reserveCapacity(samples.count - pulse.count + 1)
        for offset in 0...(samples.count - pulse.count) {
            var energy: Float = 0
            var dot: Float = 0
            for index in pulse.indices {
                let sample = samples[offset + index]
                energy += sample * sample
                dot += pulse[index] * sample
            }
            let match = energy > 0.00001 ? abs(dot) / sqrt(pulseEnergy * energy) : 0
            matches.append(match)
            best = max(best, match)
        }
        guard best >= 0.5 else { return nil }
        // Echoes produce weaker copies. Take the earliest strong arrival.
        return matches.indices.first { index in
            matches[index] >= max(0.5, best * 0.85)
                && (index == matches.count - 1 || matches[index] >= matches[index + 1])
        }
    }
}
