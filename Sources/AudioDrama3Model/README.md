# Native DRAMA-3 audio runtime

Owns typed checkpoint decoding, prompt rows, the persistent ten-codebook MTP tower,
and causal DAC encoder/decoder. `MereRunQwenModel/Drama3Backbone.swift` reuses the
Qwen3.5 attention, gated delta recurrence, and packed routed experts. AudioTTS
owns resource resolution, reference WAV preparation, and operation integration.

Original FP8 expert tensors are decoded with their 128x128 block scales and packed
into affine Q4/group-64 one expert at a time. All other model tensors retain BF16.
The codec executes in FP32 and is loaded with Core's non-executing restricted PyTorch state-dict reader.
The inference path does not launch Python or a remote server.

Safetensor reads materialize one tensor at a time, including on removable
volumes where Foundation's safe mapping option copies the entire file. The
exporter and artifact hasher release temporary Foundation read buffers within
each iteration. The codec's pinned SHA-256 is verified before restricted ZIP
and pickle parsing. Codec weights execute in FP32. Batch synthesis encodes any
reference before loading the text/tower checkpoint, then releases that checkpoint
before loading the codec for final waveform decoding. Streaming retains both
graphs to emit waveform chunks during generation. Bounded batch, reference,
streaming, and cancellation probes pass on the tested 36 GiB system; see the
[qualification record](../../docs/qualification/drama3-native-20261015/README.md)
for measured peaks, cold latency, and remaining limits. Other workloads need
separate capacity qualification. Tower masks use the embedding dtype to preserve BF16 computation;
completed temporary Metal buffers are cleared between acoustic frames and backbone
layers. Loading prepares fused expert gate/up banks one layer at a time and
releases their source banks before moving to the next layer. First-use fusion
must not retain a second copy of those packed weights. Batch requests release
resident resources after synthesis; subsequent requests reload the model.

Architecture reference: SGLang-Omni at
`2cfb3b67becb437b70751defe37e63d3af4eedb0` (Apache-2.0).
The main semantic draw and repetition-aware redraw have no top-k cap. Both
include the token that crosses their nucleus threshold. When a draw repeats a
semantic token from the last 16 frames, the redraw excludes those recent tokens
and can still select end of speech. This helps the model resume after a short
opening instead of cycling through the same quiet frames. Acoustic heads retain
top-k 30 and exclude the crossing token. Generation defaults to 1,024 acoustic frames per
segment and accepts up to 4,096. AudioTTS keeps the first and most recent
nonempty turns as separate user and assistant pairs after the system prompt.
The decoder carries a 127-frame attention cache, causal convolution tails
and transposed convolution overlap across all segments of one request.

Checkpoint: `fishaudio/drama-3@dd64a85cd82e9521f7202610ede97b367fc83946`.
Built with Fish Audio. Weights remain subject to the Fish Audio Community License.
