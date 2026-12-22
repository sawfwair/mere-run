# Magenta RealTime 3

The streaming SpectroStream encoder consumes 1,920 stereo samples per channel
per step. The exported MLX transformer consumes the previous audio frame's
tokens, conditions on MusicCoCa style and role tokens, and emits stereo PCM.
Both exports retain their own state for the lifetime of a session.

The C bridge in `scripts/magentart` loads the pinned Google exports and their
state. `scripts/rebuild_magentart3_xcframework.sh` builds the downloadable framework
with upstream MLX, TensorFlow Lite, and SentencePiece. The Swift runtime in
this directory owns framing, stream lifetime, capture, and playback.

Live playback primes at 6,144 samples per channel. It schedules the first
buffer using the model's 200 ms lead after capture and the estimated or
measured device round trip. The loopback calibration measures a short tone
before the live session starts. File rendering follows the input timeline.

For 48 kHz planar float mono or stereo input, the sink callback writes to a
bounded single-producer, single-consumer queue. The inference worker reads the
samples and their timestamps. Other input formats use the resampling tap.
