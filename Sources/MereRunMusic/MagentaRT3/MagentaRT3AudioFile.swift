#if os(macOS)
import AudioToolbox
import Foundation

final class MagentaRT3AudioFile {
    private let file: ExtAudioFileRef
    private let channels: UInt32

    init(url: URL, rate: Double, channels: UInt32) throws {
        var opened: ExtAudioFileRef?
        let openStatus = ExtAudioFileOpenURL(url as CFURL, &opened)
        guard openStatus == noErr, let file = opened else {
            throw MagentaRT3.Failure.invalid("Cannot open audio at \(url.path) (Core Audio \(openStatus)).")
        }
        var format = AudioStreamBasicDescription(
            mSampleRate: rate, mFormatID: kAudioFormatLinearPCM, mFormatFlags: kAudioFormatFlagsNativeFloatPacked,
            mBytesPerPacket: 4 * channels, mFramesPerPacket: 1, mBytesPerFrame: 4 * channels,
            mChannelsPerFrame: channels, mBitsPerChannel: 32, mReserved: 0
        )
        let status = ExtAudioFileSetProperty(
            file, kExtAudioFileProperty_ClientDataFormat, UInt32(MemoryLayout<AudioStreamBasicDescription>.size), &format
        )
        guard status == noErr else {
            ExtAudioFileDispose(file)
            throw MagentaRT3.Failure.invalid("Cannot convert audio at \(url.path) (Core Audio \(status)).")
        }
        self.file = file
        self.channels = channels
    }

    deinit {
        ExtAudioFileDispose(file)
    }

    func read(maxFrames: Int) throws -> [Float] {
        var frames = UInt32(maxFrames)
        var samples = [Float](repeating: 0, count: maxFrames * Int(channels))
        let status = samples.withUnsafeMutableBufferPointer { samples in
            var list = AudioBufferList(
                mNumberBuffers: 1,
                mBuffers: AudioBuffer(
                    mNumberChannels: channels, mDataByteSize: UInt32(samples.count * 4), mData: samples.baseAddress
                )
            )
            return ExtAudioFileRead(file, &frames, &list)
        }
        guard status == noErr else {
            throw MagentaRT3.Failure.invalid("Cannot read the next audio frame (Core Audio \(status)).")
        }
        samples.removeLast(samples.count - Int(frames * channels))
        return samples
    }
}
#endif
