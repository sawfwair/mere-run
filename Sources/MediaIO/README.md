# MediaIO

`MediaIO` is the cross-platform media boundary for the CLI runtime. It keeps
Apple framework use in Apple-specific backend files and routes Linux image,
audio, and video work through `ffmpeg`/`ffprobe` subprocesses.

The target exposes small value types (`MediaImage`, `MediaAudioBuffer`, and
`VideoFrameSequence`) plus facades for image, audio, and video operations. Core
model code should depend on these facades instead of importing AVFoundation,
CoreGraphics, ImageIO, or CoreVideo directly.

`MediaImageIO.decodeOriented` applies EXIF orientation for object conditioning
on Apple platforms. `maskingForeground` uses Vision's on-device foreground
instances to supply straight alpha for an opaque photo. FLiTo skips this
step when the input already has transparency or the user supplies the framing.

`MediaImageIO.bicubicResizedRGB` owns Pillow-compatible RGB bicubic resampling
for Clef and FalconPerception preprocessing. Its separable antialiasing filter,
fixed-point coefficients, intermediate byte rounding, and clipping are checked
against independently generated Pillow fixtures. The ordinary `resized` helper
retains its existing nearest-neighbor behavior.

`rescaledRGBCHWFloat` applies an explicit FP32 rescale factor before optional
minus-one-to-one normalization. Clef uses multiplication by its processor's
factor to retain reference rounding at BF16 boundaries; `rgbCHWFloat` keeps
its existing division arithmetic for other callers.

`decodeWithPillowJPEG` opts into the private, statically linked libjpeg-turbo
decoder for 8-bit JPEG inputs. It matches Pillow's full-resolution RGB sample
decoding, including chroma upsampling and CMYK conversion. Unlimited-OCR-2 uses
this entry point; `decode` and non-JPEG formats retain their platform behavior.

Linux users can override executable discovery with `MERERUN_FFMPEG` and
`MERERUN_FFPROBE`.

`MediaVideoSamplingStrategy.timestampFirstAtOrAfter` selects decoded presentation
timestamps rather than estimating frame indices from nominal FPS. Clef Omni
uses it for 2-fps sampling, including variable-rate video. Reaching the frame
cap stops decoding rather than uniformly subsampling the timeline.

`MediaDocumentIO.pdf` extracts text or, when explicitly requested by a vision
adapter, renders ordered page PNGs through PDFKit. Input, page count, raster
pixels, and encoded bytes are bounded. Image-only scans require rendering;
text-only extraction rejects them. The facade never fetches document URLs.
