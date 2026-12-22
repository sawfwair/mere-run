# Third-Party Notices

## Kyutai MIRAGE

The MIRAGE Qwen3.5 inference and stream format adapt
[Kyutai MIRAGE](https://github.com/kyutai-labs/mirage/tree/07488e44234fe8f19e53de6623a726e12cf33d3b).
Copyright (c) 2026 Kyutai. The code is licensed under the
[MIT License](./licenses/kyutai-mirage-MIT.txt). Checkpoint weights have their own
terms on Hugging Face.

## oMLX banded attention

The experimental Inkling 2 global prefill kernel adapts oMLX's
[`nax_attention.py`](https://github.com/jundot/omlx/blob/633d6cf62971262149c2b2477361487958da3915/omlx/utils/nax_attention.py)
and [`nax_tiles.py`](https://github.com/jundot/omlx/blob/633d6cf62971262149c2b2477361487958da3915/omlx/custom_kernels/nax_tiles.py)
under the Apache License 2.0. The Swift wrapper specializes the source for
Inkling 2's BF16 global attention. The upstream kernel incorporates Apple MLX
Metal routines, copyright (c) 2024-25 Apple Inc., under the MIT License.
Both license texts appear elsewhere in this file.

## Inkling 2 packed expert prefill

`Sources/MereRunInkling2Model/Inkling2ExpertPrefill.swift` adapts the packed
NVFP4 conversion and MXFP8 scale decoding from Apple MLX's
`mlx/backend/metal/kernels/fp_quantized_nax.h` and `fp8.h`, copyright
© 2025–2026 Apple Inc., under the MIT License. The MLX runtime bundle
notice below includes the license text.

## Haru

`Sources/AudioHaruModel` adapts the Haru model, MeanFlow head, VibeVoice
acoustic codec, and conversation protocol from higurashi-ai/Haru at
`7fe6b7665f8bf035998f401f8cb779fbe53f2751`, licensed under Apache License 2.0.
See <https://github.com/higurashi-ai/Haru/tree/7fe6b7665f8bf035998f401f8cb779fbe53f2751>.
The Apache License 2.0 text appears in the YuE2 notice below. Haru-4B
checkpoint weights are distributed separately under Apache License 2.0.

## Shared attention for Qwen draft blocks

`Sources/MereRunQwenModel/Q35NativeDraftAttention+Metal.swift` embeds the
shared and split-row kernels from TensorFold 1.2.7's
`zig/kernels/metal/core/shared_attention.metal`. Copyright 2026 TensorFold
contributors. The Apache License 2.0 text is included in this file's YuE2 notice.
[Pinned TensorFold source](https://github.com/ashhart/TensorFold/blob/93a2e93ecebff8aa52b88e58c5dd222516e69c5f/zig/kernels/metal/core/shared_attention.metal).

## BF16 top-k for draft proposals

`Sources/MereRunTensor/M5NativeTopK+Metal.swift` embeds TensorFold 1.2.7's
wide-row top-k kernels from `zig/kernels/metal/core/bf16_topk.metal`.
Copyright 2026 TensorFold contributors. The Apache License 2.0 text is
included in this file's YuE2 notice.
[Pinned TensorFold source](https://github.com/ashhart/TensorFold/blob/93a2e93ecebff8aa52b88e58c5dd222516e69c5f/zig/kernels/metal/core/bf16_topk.metal).

## Group-affine Q4 register experiment

`Sources/MereRunTensor/M5TiledAffineQ4+GroupAffine.swift` adapts the register
integer-code unpack, next-group prefetch, FP32 group sums, post-product affine
correction, and ordered split reduction from TensorFold 1.2.7,
`zig/kernels/metal/core/lane_projection.metal`, under Apache License 2.0:
<https://github.com/ashhart/TensorFold/tree/93a2e93ecebff8aa52b88e58c5dd222516e69c5f>.
Its operand packer derives integer-code positions from Metal's cooperative
tensor coordinates; separate tile-major scale/bias buffers and stacked gate/up
output adapt that algorithm to mere.run's immutable inference parameters.
The Apache License 2.0 text is included in this file's YuE2 notice.

## Register matrix operand experiment

`Sources/MereRunTensor/M5TiledAffineQ4+Register.swift` uses Metal Performance
Primitives register operands reviewed in TensorFold 1.2.7,
`zig/kernels/metal/core/lane_projection.metal`, under Apache License 2.0:
<https://github.com/ashhart/TensorFold/tree/v1.2.7>.
The experiment retains mere.run's staged FP16 dequantization and ordered
accumulation instead of TensorFold's post-dot-product affine correction.
The Apache License 2.0 text is included in this file's YuE2 notice.

## Indexed tree attention

`Sources/MereRunQwenModel/Q35IndexedTreeKernels.swift` adapts the vector SDPA
reduction loops from Apple MLX's `sdpa_vector.h`, copyright © 2024 Apple Inc.,
under the MIT License. Indexed reads share committed KV buffers while retaining
the native query scaling, softmax, partial dtype, and ordered reduction.
The MLX runtime bundle notice below reproduces the MIT permission notice.

## MLX packed prefill fragments

`Sources/MereRunTensor/PackedAffineQ4Prefill.swift` uses the packed QMM template,
Q4 staging, and ordered eight-term FP32 accumulation from
Apple MLX's `quantized.h` and `steel/gemm/mma.h`, copyright © 2023–2026
Apple Inc., under the MIT License. The runtime bundle notice below reproduces
the MIT permission notice. Its matrix-accelerator operand construction follows
the existing Splash-derived matrix helpers described below.

## Salesforce SOV-Transcribe-1 and DFlash

`Sources/AudioSOVTranscribeModel/`, `Sources/AudioSTT/SOVTranscribe/`, and
`scripts/model-conversion/convert_sov_coreml.py` contain native Swift/MLX
adaptations of the Salesforce SOV-Transcribe-1 and DFlash reference architectures and preprocessing. Copyright 2026 Salesforce and
The HuggingFace Inc. team. Licensed under the Apache License, Version 2.0.

Sources: [SOV-Transcribe-1](https://huggingface.co/salesforce-sovereign-intelligence/SOV-Transcribe-1/tree/505d8fae243924c0d8acdc622f7f0abab344eba3)
and [SOV-Transcribe-1-DFlash](https://huggingface.co/salesforce-sovereign-intelligence/SOV-Transcribe-1-DFlash/tree/8c0b3f3a98507d2e3dd35b1bee0f147fa3bded05).
The converter exports the audio encoder and projector. The native
implementation replaces PyTorch modules, cache handling, and model
execution with Swift/MLX and an optional Core ML audio graph. The public
configuration fixtures retain the upstream schemas. The Apache License 2.0 text is included in this file's YuE2 notice.

## Salesforce SOV-Omni-1-Mini

`Sources/AudioSOVTranscribeModel/SOVOmniProjector.swift` and the SOV-Omni
runtime under `Sources/MereRunCore/Gemma4/` implement the released audio
projector and preprocessing in Swift. The pinned Salesforce reference is
licensed under the Apache License, Version 2.0.
[SOV-Omni-1-Mini reference](https://huggingface.co/salesforce-sovereign-intelligence/SOV-Omni-1-Mini/tree/7afe5258479f60e3a1f00d44070fd8ced82f3bb4)

The optional local converter `scripts/convert-sov-omni-mlx.py` uses Apple
MLX 0.32.0, copyright © 2023 Apple Inc., under the MIT License.
[MLX 0.32.0 license](https://github.com/ml-explore/mlx/blob/v0.32.0/LICENSE)

## Fused head normalization and RoPE

`Sources/MereRunGemmaModel/Kernels/Gemma4HeadNormRoPE.metal` adapts the RMS
reduction and staged BF16 scaling from MLX's `rms_norm.metal` (copyright 2024 Apple
Inc., MIT license). The MLX runtime bundle notice below includes the license.
`Gemma4HeadNormRoPE.swift` adapts Cmlx ownership and binding from mlx-swift's
`MLXFastKernel.swift` (copyright 2024 Apple Inc., MIT license), with cached
launch configurations and current parameters supplied on every invocation.

## Dynamic int8 Metal research

`Sources/AudioSOVTranscribeModel/SOVDynamicInt8.swift`, its Metal resource, and
`scripts/model-conversion/profile_sov_metal_quant.py` use an independently
implemented block-floating int8 algorithm inspired by the staged int8 integer
accumulator rescaling in
[precisit/mlx, commit d03fed7b6965864b61c7c10fc48277e38c1a272f](https://github.com/precisit/mlx/blob/d03fed7b6965864b61c7c10fc48277e38c1a272f/mlx/backend/metal/kernels/quantized_nax.h).
The implementation uses Apple Metal Performance Primitives, exponents for both
operands, tile-major packing, and fused block Hadamard activation rotation.
The fork is MIT licensed, copyright © 2023 Apple Inc.; the MIT license text is
reproduced in the MLX runtime bundle notice below. No forked MLX runtime is
required or bundled by this experiment.

## ANEForge attention research bridge

`scripts/model-conversion/profile_sov_direct_attention.py` adapts the
asymmetric-query netplist adjustment from
[ANEForge 0.4.0](https://github.com/sbryngelson/ANEForge). This optional offline
experiment uses private system interfaces; the shipping runtime uses Core ML.

MIT License

Copyright (c) 2026 Spencer H. Bryngelson

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## Splash matrix operand construction

`Sources/MereRunTensor/M5AffineQ8Head.swift`, `M5TiledAffineQ8.swift`, and
`M5TiledAffineQ8+SwiGLU.swift` adapt Metal Performance Primitives
operand and accumulator construction from the Qwen matrix experiment and
`incoai/splash` 1.6.0, `runtime/metal/kernels/common/gguf_staged_tile.h`, under
Apache License 2.0: <https://github.com/incoai/splash/tree/1.6.0>.
The Q8 implementations read original or losslessly reordered MLX affine buffers,
stage BF16 tiles, and retain native fallback. They do not include Splash's
quantization registry or dispatch policy. The Apache License 2.0 text is included
in this file's YuE2 notice.

## Splash staged matrix operand construction

`Sources/MereRunTensor/M5AffineQ4Verification.swift` adapts the Metal Performance
Primitives operand and accumulator construction from `incoai/splash` 1.6.0,
`runtime/metal/kernels/common/gguf_staged_tile.h`, under Apache License 2.0:
<https://github.com/incoai/splash/tree/1.6.0>.
The original experiment reads MLX affine Q4 buffers and uses its own staging
mapping and split reduction. `Sources/MereRunTensor/M5TiledAffineQ4.swift` and
`M5TiledAffineQ4+SwiGLU.swift` additionally adapt the tile-major column layout,
32-channel stages, and paired per-step matrix operations from those helpers.
Their packing uses MLX array operations and retains original parameters for
fallback. They do not include Splash's quantization format registry or
calibrated dispatch policy. The Apache License 2.0 text is included in this
file's YuE2 notice.

The sigmoid expressions in
`Sources/MereRunTensor/M5AffineQ4Verification+SwiGLU.swift` and
`Sources/MereRunTensor/M5TiledAffineQ4.swift` follow MLX's
`mlx/backend/metal/kernels/unary_ops.h`, copyright © 2023–2024 Apple Inc., under
the MIT License. The MIT notice is reproduced in the MLX runtime bundle
notice below.

## libjpeg-turbo

`Sources/CMereRunJPEG/libjpeg/src/` contains the scalar decoder source closure
of libjpeg-turbo 3.2.0, pinned to
`c85e6b905bf237038faa936dab160ebfc5da0344` from
<https://github.com/libjpeg-turbo/libjpeg-turbo>. The original source files are
unmodified. Generated configuration, translation-unit selectors, and private
symbol prefixes adapt the static build to SwiftPM. This software is based in
part on the work of the Independent JPEG Group. The IJG, modified BSD, and zlib
license terms are retained in `Sources/CMereRunJPEG/LICENSE.md` and
`Sources/CMereRunJPEG/README.ijg`. Source hashes are in `upstream.json` alongside
those files.

## Unlimited-OCR-2 native runtime

`Sources/MereRunUnlimitedOCRModel/` and `Sources/MereRunCore/UnlimitedOCR/`
implement the architecture and inference equations from
[`baidu/Unlimited-OCR-2`](https://huggingface.co/baidu/Unlimited-OCR-2/tree/c14071b549f4fcab10909f3c4acc6a2edb366947),
revision `c14071b549f4fcab10909f3c4acc6a2edb366947`.
The model card declares MIT licensing. The configuration fixture and checkpoint
shape contract derive from that release. Model weights aren't bundled.

The upstream `_sparse_base_impl.py` retains copyright 2023 DeepSeek-AI and
The HuggingFace Inc. and the Apache License 2.0 notice. The decoder, RMSNorm,
MoE routing, and page-position implementation follow those equations. The
Apache License 2.0 text is included in this file's YuE2 notice.
The vision implementation follows upstream `deepencoder.py`, including the
SAM image encoder and CLIP blocks. RGB resizing uses the existing Pillow
resampler credited in the Pillow notice in this file.

MIT permission notice for the Unlimited-OCR portions:

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

This repository ships a small number of vendored third-party runtime artifacts
so a clean checkout can build and run the public `mere.run` package without an
extra bootstrap step.

It also includes small third-party evaluation fixtures where noted below.

It includes Google's two canonical Gemma 4 chat-template variants published on
2026-07-15. They are bundled as small runtime resources so known stale model
packages can receive Google's tool-calling and turn-closure fixes without
re-downloading unchanged weights. The E4B template comes from
`google/gemma-4-E4B-it` at revision
`fa62d88df2e6df5efa9d26ad6b3beaea2765f0cd`; the shared 12B/26B/31B template
comes from `google/gemma-4-12B-it` at revision
`12ace6d648d72bd41519e140f1185f34d38c7e3d`. Both upstream model repositories
identify Google as the template author and publish the model artifacts under
their accompanying Gemma terms.

Some native runtime implementations are ports of upstream open-source model
code; those source-derived implementations are noted below as well.

When any vendored artifact changes, update this file in the same pull request
with the new upstream source, version or commit when known, and license data.

## JavaScript development dependencies

The [docs build](./pnpm-lock.yaml) uses Vite 6.4.6 and Vue 3.5.47
(MIT) and source-map-js 1.3.0 (BSD-3-Clause).

The [Pi integration tests](./integrations/pi/pnpm-lock.yaml) use
`@earendil-works/pi-ai` and `@earendil-works/pi-coding-agent` 1.10.0
(MIT). The coding agent's dependency overrides select minimatch 11.0.13
(BlueOak-1.0.0) and semver 7.8.6 (ISC).

## SwiftPM networking dependencies

The following resolved packages are used by the CLI and relay server. Each is
licensed under Apache 2.0 and carries the SwiftNIO Project copyright notice.
Their upstream `NOTICE.txt` files identify additional bundled components.

| Package | Resolved version | Upstream license and notices |
| --- | --- | --- |
| [SwiftNIO](https://github.com/apple/swift-nio) | `2.103.0` | [License](https://github.com/apple/swift-nio/blob/2.103.0/LICENSE.txt), [notices](https://github.com/apple/swift-nio/blob/2.103.0/NOTICE.txt) |
| [SwiftNIO Extras](https://github.com/apple/swift-nio-extras) | `1.35.1` | [License](https://github.com/apple/swift-nio-extras/blob/1.35.1/LICENSE.txt), [notices](https://github.com/apple/swift-nio-extras/blob/1.35.1/NOTICE.txt) |
| [SwiftNIO HTTP/2](https://github.com/apple/swift-nio-http2) | `1.46.0` | [License](https://github.com/apple/swift-nio-http2/blob/1.46.0/LICENSE.txt), [notices](https://github.com/apple/swift-nio-http2/blob/1.46.0/NOTICE.txt) |

## SwiftPM inference and server dependencies

These resolved packages provide tokenization, chat templates, HTTP serving,
cryptography, logging, and metrics. Each is licensed under Apache 2.0.
Additional component notices are linked where the upstream package provides them.

| Package | Resolved version | Upstream license and notices |
| --- | --- | --- |
| [Swift Transformers](https://github.com/huggingface/swift-transformers) | `1.3.5` | [License](https://github.com/huggingface/swift-transformers/blob/1.3.5/LICENSE) |
| [Swift Jinja](https://github.com/huggingface/swift-jinja) | `2.5.2` | [License](https://github.com/huggingface/swift-jinja/blob/2.5.2/LICENSE) |
| [Hummingbird](https://github.com/hummingbird-project/hummingbird) | `2.26.0` | [License](https://github.com/hummingbird-project/hummingbird/blob/2.26.0/LICENSE.txt), [notices](https://github.com/hummingbird-project/hummingbird/blob/2.26.0/NOTICE.txt) |
| [Swift Crypto](https://github.com/apple/swift-crypto) | `4.5.2` | [License](https://github.com/apple/swift-crypto/blob/4.5.2/LICENSE.txt), [notices](https://github.com/apple/swift-crypto/blob/4.5.2/NOTICE.txt) |
| [Swift Log](https://github.com/apple/swift-log) | `1.15.1` | [License](https://github.com/apple/swift-log/blob/1.15.1/LICENSE.txt), [notices](https://github.com/apple/swift-log/blob/1.15.1/NOTICE.txt) |
| [Swift Metrics](https://github.com/apple/swift-metrics) | `2.11.0` | [License](https://github.com/apple/swift-metrics/blob/2.11.0/LICENSE.txt), [notices](https://github.com/apple/swift-metrics/blob/2.11.0/NOTICE.txt) |

## Binary package runtime dependencies

### Linux toolchain and math libraries

The Linux package script copies linked shared libraries from the build host
into `lib/`. The packaged license files are in
[`licenses/linux-runtime/`](licenses/linux-runtime/).
The Swift libraries come from the official Swift toolchain used to build each
package. The package script also copies the host's OpenBLAS library when the
executable links to it, so its exact version depends on that build host.

| Bundled library | Source project | License file |
| --- | --- | --- |
| `libswiftCore.so`, `libswiftDispatch.so`, `libswiftGlibc.so`, `libswiftRegexBuilder.so`, `libswiftSwiftOnoneSupport.so`, `libswiftSynchronization.so`, `libswift_Builtin_float.so`, `libswift_Concurrency.so`, `libswift_Differentiation.so`, `libswift_RegexParser.so`, `libswift_StringProcessing.so` | [Swift](https://github.com/swiftlang/swift) | [Apache 2.0 with Runtime Library Exception](licenses/linux-runtime/Swift-LICENSE.txt) |
| `libFoundationEssentials.so`, `libFoundationInternationalization.so` | [Swift Foundation](https://github.com/swiftlang/swift-foundation) | [Apache 2.0 with Runtime Library Exception](licenses/linux-runtime/Foundation-LICENSE.md) and [upstream component notices](licenses/linux-runtime/Foundation-NOTICE.txt) |
| `libFoundation.so`, `libFoundationNetworking.so` | [Swift Corelibs Foundation](https://github.com/swiftlang/swift-corelibs-foundation) | [Apache 2.0 with Runtime Library Exception](licenses/linux-runtime/CorelibsFoundation-LICENSE) |
| `lib_FoundationICU.so` | [Swift Foundation ICU](https://github.com/swiftlang/swift-foundation-icu) and [ICU](https://github.com/unicode-org/icu) | [Apache 2.0 with Runtime Library Exception](licenses/linux-runtime/FoundationICU-LICENSE.md) and [Unicode and bundled component notices](licenses/linux-runtime/ICU-LICENSE) |
| `libdispatch.so` | [Swift Corelibs Libdispatch](https://github.com/swiftlang/swift-corelibs-libdispatch) | [Apache 2.0 with Runtime Library Exception](licenses/linux-runtime/Libdispatch-LICENSE) |
| `libBlocksRuntime.so` | [Swift Corelibs BlocksRuntime](https://github.com/swiftlang/swift-corelibs-blocksruntime) | [Apache 2.0 with Runtime Library Exception](licenses/linux-runtime/BlocksRuntime-LICENSE) |
| `libopenblas.so.0` | [OpenBLAS](https://github.com/OpenMathLib/OpenBLAS) | [BSD 3-Clause](licenses/linux-runtime/OpenBLAS-LICENSE) |

The Swift license files come from the upstream `swift-6.1-RELEASE` tags, except
BlocksRuntime, which uses commit `63319b62157ceb7642d91d42eac22b99555568f8`.
The ICU license comes from `release-74-2`; the OpenBLAS license comes from
commit `63d7f22e42577e413c2775d84daaa1da24c8cc46`. The supplemental Swift
Foundation notice comes from commit `6669273aa38c2306cca8baf92560c92c7b447d1d`.
These source references identify the notice texts; they do not assert that
every build host supplied the same library revision. Check the packaged library
versions and hashes for each release. The ICU license also describes build
scripts; the Linux runtime package does not include those scripts.

### Sparkle for macOS updates

- purpose: secure discovery, verification, and atomic installation of signed
  MereRun macOS app updates
- upstream project: [`sparkle-project/Sparkle`](https://github.com/sparkle-project/Sparkle),
  version `2.9.5`; MIT with the bundled component notices below
- package location: `MereRun.app/Contents/Frameworks/Sparkle.framework`

```text
Copyright (c) 2006-2013 Andy Matuschak.
Copyright (c) 2009-2013 Elgato Systems GmbH.
Copyright (c) 2011-2014 Kornel Lesiński.
Copyright (c) 2015-2017 Mayur Pawashe.
Copyright (c) 2014 C.W. Betts.
Copyright (c) 2014 Petroules Corporation.
Copyright (c) 2014 Big Nerd Ranch.
All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files (the "Software"), to deal in
the Software without restriction, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of
the Software, and to permit persons to whom the Software is furnished to do so,
subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

bspatch.c and bsdiff.c, from bsdiff 4.3:

Copyright 2003-2005 Colin Percival
All rights reserved

Redistribution and use in source and binary forms, with or without modification,
are permitted providing that the following conditions are met:
1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE AUTHOR ``AS IS'' AND ANY EXPRESS OR IMPLIED
WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF
MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO
EVENT SHALL THE AUTHOR BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR
BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER
IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.

sais.c and sais.h, from sais-lite:

Copyright (c) 2008-2010 Yuta Mori All Rights Reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files (the "Software"), to deal in
the Software without restriction, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of
the Software, and to permit persons to whom the Software is furnished to do so,
subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

Portable C implementation of Ed25519, from https://github.com/orlp/ed25519:

Copyright (c) 2015 Orson Peters <orsonpeters@gmail.com>

This software is provided 'as-is', without any express or implied warranty. In
no event will the authors be held liable for any damages arising from the use
of this software.

Permission is granted to anyone to use this software for any purpose, including
commercial applications, and to alter it and redistribute it freely, subject
to the following restrictions:

1. The origin of this software must not be misrepresented; you must not claim
   that you wrote the original software. If you use this software in a product,
   an acknowledgment in the product documentation would be appreciated but is
   not required.
2. Altered source versions must be plainly marked as such, and must not be
   misrepresented as being the original software.
3. This notice may not be removed or altered from any source distribution.

SUSignatureVerifier.m:

Copyright (c) 2011 Mark Hamlin.
All rights reserved.

Redistribution and use in source and binary forms, with or without modification,
are permitted providing that the following conditions are met:
1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE AUTHOR ``AS IS'' AND ANY EXPRESS OR IMPLIED
WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF
MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO
EVENT SHALL THE AUTHOR BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR
BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER
IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
```

### NVIDIA CUTLASS CUDA JIT headers

- purpose: Linux CUDA packages bundle the CUTLASS and CuTe headers required by
  MLX native quantized kernels at NVRTC compile time
- upstream project: [`NVIDIA/cutlass`](https://github.com/NVIDIA/cutlass),
  version `4.4.2`; BSD-3-Clause
- package location: `include/cute`, `include/cutlass`, and
  `include/CUTLASS-LICENSE.txt`; the Python CuTe DSL subtree is not bundled

```text
Copyright (c) 2017 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: BSD-3-Clause

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
this list of conditions and the following disclaimer in the documentation
and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
contributors may be used to endorse or promote products derived from
this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

### ONNX Runtime for macOS face analysis

- purpose: executes the managed Buffalo-L detector and ArcFace recognizer
- Swift package: [`readdle/swift-onnxruntime`](https://github.com/readdle/swift-onnxruntime),
  version `1.20.1`, revision `f5c95540cc857b797c0d61cc62e398ad8688e5de`; MIT
- binary runtime: [Microsoft ONNX Runtime](https://github.com/microsoft/onnxruntime),
  version `1.20.1`; MIT
- package artifact checksum:
  `31017531ebb064f1903a73ca5d55597ac49b6ae32360eb2482fb2f435342fdad`

Face model weights are downloaded separately by `mere.run model pull` and are
not vendored in this repository.

The same separation applies to every managed model: mere.run ships model
runtime code and source-level notices, not model weights. Managed models that
are access-gated or carry material non-commercial, research-only, or revenue-
limited terms require explicit user acknowledgement before a new download. A
custom license alone does not trigger the mere.run gate. Their
exact source revisions and component-level license URLs are preserved in the
installed `mererun_model.json`; the authoritative inventory is in
[`docs/model-sources.md`](./docs/model-sources.md#restricted-model-downloads).
These third-party terms are separate from mere.run's source license, and the
user is responsible for determining whether an intended use complies.

#### Microsoft ONNX Runtime license

```text
MIT License

Copyright (c) Microsoft Corporation

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

#### Readdle swift-onnxruntime license

```text
MIT License

Copyright (c) 2024 Readdle Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Evaluation fixtures

### HumanEval slice

- purpose: three public HumanEval tasks embedded in `model benchmark code`
- upstream project: [`openai/human-eval`](https://github.com/openai/human-eval)
- included tasks: `HumanEval/0`, `HumanEval/3`, `HumanEval/8`
- license: MIT

```
The MIT License

Copyright (c) OpenAI (https://openai.com)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Source-derived runtime implementations

### NVIDIA Parakeet TDT 0.6B v3 Core ML/MLX package

- purpose: optional Mere conversion of the Parakeet FastConformer encoder for
  execution through Apple's Core ML framework and compact MLX TDT decoder;
  no model weights are vendored in this repository
- official model: [`nvidia/parakeet-tdt-0.6b-v3`](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3),
  revision `541d1f99c6b0c3cd0b11a95167540bb8edefd82b`
- checkpoint and converted-weight license: Creative Commons Attribution 4.0
  International (CC BY 4.0)
- conversion tool and Swift provider: Mere code under this repository's MIT
  License

The converter verifies the official checkpoint byte count and SHA-256 before
export and writes the source revision, tool versions, and a complete compiled
artifact hash closure into the output. A converted artifact remains an
adaptation of NVIDIA's weights: redistribution must preserve attribution and
the CC BY 4.0 license notice. See the
[official license text](https://creativecommons.org/licenses/by/4.0/legalcode).

### mlx-serve

Flash-Next disk-backed PLE lookup and incremental QSA key caching are adapted
from [`ddalcu/mlx-serve`](https://github.com/ddalcu/mlx-serve), revision
`09970f9bd3051fa2f39fc03e7df3d4a937c37e2e`. License: MIT.

`Sources/MereRunInkling2Model/Inkling2SplitAttention.swift` adapts the
Inkling 2 `relsplit.metal` and `relcomb.metal` kernels from revision
`2fe9be834a601c70ef1a597563026340f0e722fe`. License: MIT.

```text
MIT License

Copyright (c) 2026 David Dalcu

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### Qwen4Exp sparse-attention reference

The native QSA micro-block selection, index-key pooling, and sparse-attention
math in `Sources/MereRunCore/Q35/Q38QSAIndexer.swift` and
`Sources/MereRunCore/Q35/Q38SparseAttention.swift` are adapted from Ollama's
`x/models/qwen4_exp/blocks.go` and `qsa.go` at commit
`39f7f91563f65dd8e6183a5be1855820bf6e0ba8`.
Upstream: <https://github.com/ollama/ollama>. License: MIT.

```text
Copyright (c) Ollama

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### MLX Fast Qwen3.8 decode-kernel provenance

- purpose: the macOS Metal path for serial-exact affine 4-bit, group-size-64
  matrix-vector multiplication at speculative verification widths 2 through 9,
  plus the proposal-only affine-Q2 readout, top-32 selector, and exact
  affine-Q4 reranker
- upstream project:
  [`Layr-Labs/qwen-3.8-mtp-challenge`](https://github.com/Layr-Labs/qwen-3.8-mtp-challenge),
  revision `0863b06ac16e26e48fc06e97444095b00feb66d4`
- upstream file: `Vendor/mlx-swift-lm/Libraries/MLXLLM/Models/Qwen35.swift`
- license: MIT, Copyright (c) 2026 Layr Labs, Inc.

### Qwen3.5/3.6 GDN verification prework provenance

- purpose: the macOS Metal kernel that fuses Qwen-family gated-delta
  convolution, SiLU, q/k/v preparation, RMS normalization, scaling, and
  convolution-state advance during MTP target verification
- upstream project: [`jundot/omlx`](https://github.com/jundot/omlx), tag
  `v0.6.1`, revision `b587575f3696fbc86c236b906684a48a92f8b118`
- upstream file: `omlx/patches/qwen35_gdn_prework.py`
- lineage noted by the upstream project: adapted from `mlx-serve`, itself a port of the
  `mlxfast-challenge` Qwen3.5 packed GDN prework kernel
- license: [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0)

### Poolside Laguna 2.1 native runtime

- purpose: native Swift/MLX loading, attention, routed-MoE, tokenizer/template,
  tool parsing, DFlash, and guarded acceleration support for Poolside Laguna
  2.1 checkpoints; no model weights are vendored in this repository
- managed Laguna S source: `poolside/Laguna-S-2.1-NVFP4-mlx` revision
  `e6a961c3bbebfffd8fa5b42f243e375504f41edd`
- canonical released Laguna XS model: `poolside/Laguna-XS-2.1-NVFP4`
- managed MLX-native Laguna XS source:
  `poolside/Laguna-XS-2.1-NVFP4-mlx` revision
  `841778bda563a36104dd521e37d99218e46f4f25`
- license: OpenMDW License Agreement 1.1; managed downloads retain the
  checkpoint's license and attribution files
- permitted use: OpenMDW-1.1 allows commercial and non-commercial use subject
  to its attribution and acceptable-use terms

### MiniMax-H3 serving and acceleration research

- purpose: selected MiniMax-H3 serving behavior, deterministic oracle fixtures,
  and opt-in kernel and algorithm research were translated from or validated
  against [`antirez/h3.c`](https://github.com/antirez/h3.c) at commit
  `03cb1339825feb19bcafcc60685680cb9ec6e2fe`
- distribution boundary: h3.c source code, binaries, and libraries are not
  vendored, linked, or shipped by this repository; `scripts/h3c-oracle.sh`
  fetches the pinned external source into the ignored `.build/` directory only
  when a contributor explicitly invokes it
- license: h3.c is MIT-licensed; the transferred dynamic symmetric int8
  activation-quantization design is included in the upstream BSD-3-Clause
  notice reproduced below

```text
MIT License

Copyright (c) 2026 Salvatore Sanfilippo

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

h3.c's upstream third-party notice states that its rectangular Morton decoder
and dynamic symmetric int8 quantization / Metal 4 TensorOps scheduling design
are adapted from ccv's Metal FlashAttention `NAMatMulKernel` and
`NAInt8MatMulKernel`. Of those elements, only the dynamic symmetric int8
activation-quantization design informed this repository; mere.run does not
implement h3.c's Morton decoder or TensorOps scheduler. The upstream notice is
reproduced in full:

```text
Copyright (c) 2010, Liu Liu
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

- Redistributions of source code must retain the above copyright notice,
  this list of conditions and the following disclaimer.
- Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.
- Neither the name of the authors nor the names of its contributors may be
  used to endorse or promote products derived from this software without
  specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

### Sortformer speaker-diarization runtime

- purpose: native Swift/MLX implementation of the Sortformer model graph,
  feature extraction, checkpoint loading, and diarization post-processing; no
  model weights are vendored in this repository
- adapted source: [`Blaizzy/mlx-audio-swift`](https://github.com/Blaizzy/mlx-audio-swift)
  commit `4266f988d170a83017d1e82e2e4654602f277f1d`; MIT License
- converted model: [`mlx-community/diar_streaming_sortformer_4spk-v2.1-fp16`](https://huggingface.co/mlx-community/diar_streaming_sortformer_4spk-v2.1-fp16)
  revision `e23e6404bd9859e93edbf94a740eb1c7fc58f12e`; installed separately
- source model: [`nvidia/diar_streaming_sortformer_4spk-v2.1`](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2.1),
  revision `fafaab5faa1617a0ca52d38dd3dc4bd636800d3d`; governed by the NVIDIA
  Open Model License; the public, ungated managed pull retains source
  provenance and does not add a separate mere.run acceptance gate

```text
MIT License

Copyright (c) 2025 Prince Canuma

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### Nemotron 3 Diarization native runtime

- purpose: native Swift/MLX implementation of NVIDIA's eight-speaker
  feature-stacking Transformer, high-resolution output head, and cache-aware
  diarization; no model weights are vendored in this repository
- architecture and streaming reference:
  [`NVIDIA/NeMo`](https://github.com/NVIDIA/NeMo) commit
  `cf724ac337d1ebc7d0dda1e23fb80916f52927a5`; Apache License 2.0
- official model: [`nvidia/Nemotron-3-Diarization`](https://huggingface.co/nvidia/Nemotron-3-Diarization)
  revision `723e19c601d99b7e58fba6a14e32153e0afe48d9`; installed separately
  under OpenMDW-1.1, whose text appears in the Cosmos3-Edge notice below

### Cosmos3-Edge native omnimodal runtime

- purpose: native Swift/MLX implementation of the Cosmos3-Edge transformer,
  VAE, action encoder/decoder, scheduler, tokenizer, vision reasoner, and
  resident world-session behavior; no model weights are vendored in this
  repository
- architecture and reference implementation:
  [`NVIDIA/cosmos-framework`](https://github.com/NVIDIA/cosmos-framework) commit
  `ed8287fd7477113f8ac4f6b84290514d55cf0cdc`; OpenMDW License Agreement 1.1
- upstream copyright:
  `Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.`
- official model: [`nvidia/Cosmos3-Edge`](https://huggingface.co/nvidia/Cosmos3-Edge)
  revision `6f58f6b4c91288838e60b6bcb2cc45d997e961de`; installed separately
  through the managed model store, including its `LICENSE.md`; OpenMDW-1.1
  acceptance occurs by exercising the licensed rights, without a separate
  mere.run acceptance gate
- VAE and scheduler behavioral reference:
  [`huggingface/diffusers`](https://github.com/huggingface/diffusers) v0.39.0,
  commit `a3608b512ed7248499a44c61d954965ed9bdae4d`; Apache License 2.0
- parity fixtures: small generated numerical traces, tensor inventories, and
  scheduler/action reference values only; they do not contain model weights

The OpenMDW-1.1 license accompanying the pinned NVIDIA Model Materials is
reproduced in full below:

```text
Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.


OpenMDW License Agreement, version 1.1 (OpenMDW-1.1)

By exercising rights granted to you under this agreement, you accept and agree
to its terms.

As used in this agreement, "Model Materials" means the materials provided to
you under this agreement, consisting of: (1) one or more machine learning
models (including architecture and parameters); and (2) all related artifacts
(including associated data, documentation and software) that are provided to
you hereunder.

Subject to your compliance with this agreement, permission is hereby granted,
free of charge, to deal in the Model Materials without restriction, including
under all copyright, patent, database, and trade secret rights included or
embodied therein.

If you distribute any portion of the Model Materials, you shall retain in your
distribution (1) a copy of this agreement, and (2) all copyright notices and
other notices of origin included in the Model Materials that are applicable to
your distribution.

If you file, maintain, or voluntarily participate in a lawsuit against any
person or entity asserting that the Model Materials directly or indirectly
infringes any patent or copyright, then all rights and grants made to you
hereunder are terminated, unless that lawsuit was in response to a
corresponding lawsuit first brought against you.

This agreement does not impose any restrictions or obligations with respect to
any use, modification, or sharing of any outputs generated by using the Model
Materials.

THE MODEL MATERIALS ARE PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE, TITLE, NONINFRINGEMENT, ACCURACY, OR THE
ABSENCE OF LATENT OR OTHER DEFECTS OR ERRORS, WHETHER OR NOT DISCOVERABLE, ALL
TO THE GREATEST EXTENT PERMISSIBLE UNDER APPLICABLE LAW.

YOU ARE SOLELY RESPONSIBLE FOR (1) CLEARING RIGHTS OF OTHER PERSONS THAT MAY
APPLY TO THE MODEL MATERIALS OR ANY USE THEREOF, INCLUDING WITHOUT LIMITATION
ANY PERSON'S COPYRIGHTS OR OTHER RIGHTS INCLUDED OR EMBODIED IN THE MODEL
MATERIALS; (2) OBTAINING ANY NECESSARY CONSENTS, PERMISSIONS OR OTHER RIGHTS
REQUIRED FOR ANY USE OF THE MODEL MATERIALS; OR (3) PERFORMING ANY DUE
DILIGENCE OR UNDERTAKING ANY OTHER INVESTIGATIONS INTO THE MODEL MATERIALS OR
ANYTHING INCORPORATED OR EMBODIED THEREIN.

IN NO EVENT SHALL THE PROVIDERS OF THE MODEL MATERIALS BE LIABLE FOR ANY CLAIM,
DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE MODEL MATERIALS, THE
USE THEREOF OR OTHER DEALINGS THEREIN.
```

### Native VFX geometry and reconstruction ports

The following native Swift/MLX implementations reproduce model graphs and
pre/post-processing behavior from pinned permissively licensed upstream code.
Model weights are downloaded separately into the user's model store and are
verified against the exact repository revision, byte count, and SHA-256 listed
in `Sources/MereRunCore/Geometry/GeometryModelPins.swift`. Direct managed model
installs also contain `MERERUN_UPSTREAM_LICENSE`, materialized from the pinned
source revision and checksum-verified as part of runtime readiness.

- **MoGe-2 ViT-S Normal** — geometry, camera, normal, and validity inference
  derived from [`microsoft/MoGe`](https://github.com/microsoft/MoGe) commit
  `07444410f1e33f402353b99d6ccd26bd31e469e8`; MIT. Its DINOv2 encoder behavior
  derives from [`facebookresearch/dinov2`](https://github.com/facebookresearch/dinov2);
  Apache License 2.0.
- **Video Depth Anything Small and Metric Small** — temporal depth graph and
  windowing derived from
  [`DepthAnything/Video-Depth-Anything`](https://github.com/DepthAnything/Video-Depth-Anything)
  commit `4f5ae23172ba60fd7bc11ef671cca678842c7072`; Apache License 2.0. The shared
  DINOv2 encoder remains Apache License 2.0.
- **Depth Anything 3 Small** — multiview depth, confidence, camera, and pose
  conditioning derived from
  [`ByteDance-Seed/Depth-Anything-3`](https://github.com/ByteDance-Seed/Depth-Anything-3)
  commit `41736238f5bced4debf3f2a12375d2466874866d`; Apache License 2.0. The shared
  DINOv2 encoder remains Apache License 2.0.
- **Marigold V2 depth** — single-step dense-prediction inference (latent
  normalization, fixed-timestep velocity step, and channel readout) derived from
  [`huawei-bayerlab/marigold-v2`](https://github.com/huawei-bayerlab/marigold-v2);
  Apache License 2.0. Adapter and prompt-embedding weights are pinned to
  [`huawei-bayerlab/marigold-v2-0`](https://huggingface.co/huawei-bayerlab/marigold-v2-0)
  revision `6fd6d1ca246c9d2d99a4d8ac375a4eccc87178ad` in
  `Sources/MereRunCore/MarigoldV2/MarigoldV2Resources.swift` rather than in
  `GeometryModelPins.swift`. The frozen base model
  [`Qwen/Qwen-Image-Edit-2509`](https://huggingface.co/Qwen/Qwen-Image-Edit-2509)
  keeps its own license and is downloaded separately.
- **TripoSR** — reconstruction graph, camera conditioning, field decoder, and
  preprocessing derived from
  [`VAST-AI-Research/TripoSR`](https://github.com/VAST-AI-Research/TripoSR)
  commit `107cefdc244c39106fa830359024f6a2f1c78871`; MIT. The exact MIT license is
  mandatory in every converted package.
- **InstantMesh Base reconstruction** — sparse-view reconstruction graph,
  official camera conditioning, learned field, deformation, color, and the
  behavioral contract for the upstream empty-field sign repair follow
  [`TencentARC/InstantMesh`](https://github.com/TencentARC/InstantMesh) commit
  `08822c52fdc399b93ea00e4fa9e596344ed52ccc`; Apache License 2.0. The exact
  Apache-2.0 license is mandatory in every converted package. The native sign
  repair and polygonizer are independently implemented in Swift.

The InstantMesh integration is reconstruction-only. It does not include the
Zero123++ view generator or its weights. It also does not copy, import, compile,
or distribute NVIDIA's separately proprietary FlexiCubes or renderer source;
mesh topology is produced by mere.run's native marching-tetrahedra code and no
FlexiCubes topology-parity claim is made.

### FLiTo image-to-3D inference

The Swift/MLX implementation in `Sources/MereRun3D/FLiTo/` follows
[Apple's FLiTo reference](https://github.com/apple-aiml-research/ml-flito/tree/8eb704e8fc34c09b86e939cfe105ced95a1cb78c)
and its published inference recipes. Reference software copyright (C) 2026
Apple Inc. All Rights Reserved. See Apple's
[software license](https://github.com/apple-aiml-research/ml-flito/blob/8eb704e8fc34c09b86e939cfe105ced95a1cb78c/LICENSE).
The native implementation uses Apple Vision for opaque photographs and the
shared Swift marching-tetrahedra extractor for the optional mesh.

Apple Machine Learning Research Model is licensed under the Apple Machine
Learning Research Model License Agreement. The [separately downloaded
FLiTo weights](https://huggingface.co/apple/FLiTo/tree/b84cb6fe868b9724c27b9c832dccd743c9af7d9a)
are restricted to research purposes under [that agreement](https://huggingface.co/apple/FLiTo/blob/b84cb6fe868b9724c27b9c832dccd743c9af7d9a/LICENSE).
Managed installations retain the license. The encoder comes from
[DINOv2 with registers](https://huggingface.co/facebook/dinov2-with-registers-large)
and the sparse structure decoder from
[TRELLIS-image-large](https://huggingface.co/microsoft/TRELLIS-image-large).
This repository contains no FLiTo checkpoints.

The native writer and Studio reader implement the
[SPZ v3 format](https://github.com/nianticlabs/spz/tree/affd0ecea7fbb4c265ee119475af7ee5b2997482)
and use system zlib. The [MIT-licensed reference codec](https://github.com/nianticlabs/spz/blob/affd0ecea7fbb4c265ee119475af7ee5b2997482/LICENSE)
is copyright (c) 2024 Niantic Labs.

### AP-BWE

- purpose: native Swift/MLX 16 kHz to 48 kHz speech bandwidth extension
- upstream project: [`yxlu-0102/AP-BWE`](https://github.com/yxlu-0102/AP-BWE)
- upstream commit used for the port: `751710f22404c27e5bcc983248f8b856a04b8422`
- code and pretrained-weight license: MIT

The model checkpoint is downloaded separately into the user's model store.
Managed installs retain and verify the upstream code and weights license files.

```text
MIT License

Copyright (c) 2023 Ye-Xin Lu

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### UniverSR

- purpose: native Swift/MLX general-audio super-resolution to 48 kHz
- upstream project: [`woongzip1/UniverSR`](https://github.com/woongzip1/UniverSR)
- upstream commit used for the port: `26dc21c44e11f9f19e823f02b0d4641dd5ea5af2`
- source-code license: MIT
- official checkpoint: [`woongzip1/universr-audio`](https://huggingface.co/woongzip1/universr-audio)
- checkpoint revision: `1c3294844285af851b6ffa56cbde4e43cd41fc2b`
- checkpoint license: Creative Commons Attribution 4.0 International (CC BY 4.0)

The model checkpoint is downloaded separately into the user's model store.
Managed installs retain the official model card and verify it alongside the
checkpoint and source configuration. The checkpoint license is not MIT; users
redistributing the weights or adaptations must preserve the CC BY 4.0
attribution and license notice. See the official license text at
<https://creativecommons.org/licenses/by/4.0/legalcode>.

```text
MIT License

Copyright (c) 2026 Woongjib Choi, DSPAI Lab, Yonsei University

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### MuScriptor

- purpose: native MLX audio-to-MIDI model, tokenizer, event decoder, and MIDI behavior
- upstream project: [`muscriptor/muscriptor`](https://github.com/muscriptor/muscriptor)
- upstream commit used for the port: `964e2350d5677eb3c3ca4d29e0e03286671e910a`
- license: MIT (model weights are separate and remain CC BY-NC 4.0)

```
MIT License

Copyright (c) 2026 Kyutai x Mirelo

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### MMAudio and bundled conditioning/decoding models

- purpose: native Swift/MLX text-to-audio and synchronized video-to-audio
  runtime
- architecture source: [`hkchengrex/MMAudio`](https://github.com/hkchengrex/MMAudio)
  at commit `974010a026c731054592d8f777218bd9d85a6c24`; MIT
- MMAudio model weights: downloaded separately; CC-BY-NC-4.0
- DFN5B CLIP model: downloaded separately from
  `apple/DFN5B-CLIP-ViT-H-14-378`; Apple Machine Learning Research Model
  License Agreement (research-only)
- BigVGAN-v2 source and model: downloaded separately from
  `nvidia/bigvgan_v2_44khz_128band_512x`; MIT

Managed installs retain the exact Apple and NVIDIA license files at
`clip/LICENSE` and `bigvgan/LICENSE`. These model licenses are separate from
the mere.run source license and from the MIT license on the MMAudio graph.

## Vendored artifacts

### Instrument Serif font for Studio display text

- purpose: headlines in the macOS Studio (registered for the app process at
  launch by `MereRunTheme.Brand`)
- upstream project: [`Instrument/instrument-serif`](https://github.com/Instrument/instrument-serif);
  SIL Open Font License 1.1
- package location: `apps/macos/StudioUI/Resources/Fonts/InstrumentSerif-Regular.ttf`,
  the web font in `design/nouveau/fonts/display.woff2` saved as TrueType,
  with the license beside it in `InstrumentSerif-OFL.txt`; shipped in
  `MereRun.app/Contents/Resources/MereRun_StudioUI.bundle/Fonts`

```text
Copyright 2022 The Instrument Serif Project Authors (https://github.com/Instrument/instrument-serif)

This Font Software is licensed under the SIL Open Font License, Version 1.1.
This license is copied below, and is also available with a FAQ at:
https://scripts.sil.org/OFL


-----------------------------------------------------------
SIL OPEN FONT LICENSE Version 1.1 - 26 February 2007
-----------------------------------------------------------

PREAMBLE
The goals of the Open Font License (OFL) are to stimulate worldwide
development of collaborative font projects, to support the font creation
efforts of academic and linguistic communities, and to provide a free and
open framework in which fonts may be shared and improved in partnership
with others.

The OFL allows the licensed fonts to be used, studied, modified and
redistributed freely as long as they are not sold by themselves. The
fonts, including any derivative works, can be bundled, embedded,
redistributed and/or sold with any software provided that any reserved
names are not used by derivative works. The fonts and derivatives,
however, cannot be released under any other type of license. The
requirement for fonts to remain under this license does not apply
to any document created using the fonts or their derivatives.

DEFINITIONS
"Font Software" refers to the set of files released by the Copyright
Holder(s) under this license and clearly marked as such. This may
include source files, build scripts and documentation.

"Reserved Font Name" refers to any names specified as such after the
copyright statement(s).

"Original Version" refers to the collection of Font Software components as
distributed by the Copyright Holder(s).

"Modified Version" refers to any derivative made by adding to, deleting,
or substituting -- in part or in whole -- any of the components of the
Original Version, by changing formats or by porting the Font Software to a
new environment.

"Author" refers to any designer, engineer, programmer, technical
writer or other person who contributed to the Font Software.

PERMISSION & CONDITIONS
Permission is hereby granted, free of charge, to any person obtaining
a copy of the Font Software, to use, study, copy, merge, embed, modify,
redistribute, and sell modified and unmodified copies of the Font
Software, subject to the following conditions:

1) Neither the Font Software nor any of its individual components,
in Original or Modified Versions, may be sold by itself.

2) Original or Modified Versions of the Font Software may be bundled,
redistributed and/or sold with any software, provided that each copy
contains the above copyright notice and this license. These can be
included either as stand-alone text files, human-readable headers or
in the appropriate machine-readable metadata fields within text or
binary files as long as those fields can be easily viewed by the user.

3) No Modified Version of the Font Software may use the Reserved Font
Name(s) unless explicit written permission is granted by the corresponding
Copyright Holder. This restriction only applies to the primary font name as
presented to the users.

4) The name(s) of the Copyright Holder(s) or the Author(s) of the Font
Software shall not be used to promote, endorse or advertise any
Modified Version, except to acknowledge the contribution(s) of the
Copyright Holder(s) and the Author(s) or with their explicit written
permission.

5) The Font Software, modified or unmodified, in part or in whole,
must be distributed entirely under this license, and must not be
distributed under any other license. The requirement for fonts to
remain under this license does not apply to any document created
using the Font Software.

TERMINATION
This license becomes null and void if any of the above conditions are
not met.

DISCLAIMER
THE FONT SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO ANY WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT
OF COPYRIGHT, PATENT, TRADEMARK, OR OTHER RIGHT. IN NO EVENT SHALL THE
COPYRIGHT HOLDER BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
INCLUDING ANY GENERAL, SPECIAL, INDIRECT, INCIDENTAL, OR CONSEQUENTIAL
DAMAGES, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF THE USE OR INABILITY TO USE THE FONT SOFTWARE OR FROM
OTHER DEALINGS IN THE FONT SOFTWARE.
```

### Caveat font for the Studio wordmark

- purpose: the `mere.` wordmark in the macOS Studio sidebar (Caveat Medium,
  registered for the app process at launch by `MereRunTheme.Brand`)
- upstream project: [`googlefonts/caveat`](https://github.com/googlefonts/caveat),
  the variable `Caveat[wght].ttf` as published in
  [`google/fonts`](https://github.com/google/fonts/tree/main/ofl/caveat);
  SIL Open Font License 1.1
- package location: `apps/macos/StudioUI/Resources/Fonts/Caveat[wght].ttf`
  with the license beside it in `OFL.txt`; shipped in
  `MereRun.app/Contents/Resources/MereRun_StudioUI.bundle/Fonts`

```text
Copyright 2014 The Caveat Project Authors (https://github.com/googlefonts/caveat)

This Font Software is licensed under the SIL Open Font License, Version 1.1.
This license is copied below, and is also available with a FAQ at:
http://scripts.sil.org/OFL


-----------------------------------------------------------
SIL OPEN FONT LICENSE Version 1.1 - 26 February 2007
-----------------------------------------------------------

PREAMBLE
The goals of the Open Font License (OFL) are to stimulate worldwide
development of collaborative font projects, to support the font creation
efforts of academic and linguistic communities, and to provide a free and
open framework in which fonts may be shared and improved in partnership
with others.

The OFL allows the licensed fonts to be used, studied, modified and
redistributed freely as long as they are not sold by themselves. The
fonts, including any derivative works, can be bundled, embedded,
redistributed and/or sold with any software provided that any reserved
names are not used by derivative works. The fonts and derivatives,
however, cannot be released under any other type of license. The
requirement for fonts to remain under this license does not apply
to any document created using the fonts or their derivatives.

DEFINITIONS
"Font Software" refers to the set of files released by the Copyright
Holder(s) under this license and clearly marked as such. This may
include source files, build scripts and documentation.

"Reserved Font Name" refers to any names specified as such after the
copyright statement(s).

"Original Version" refers to the collection of Font Software components as
distributed by the Copyright Holder(s).

"Modified Version" refers to any derivative made by adding to, deleting,
or substituting -- in part or in whole -- any of the components of the
Original Version, by changing formats or by porting the Font Software to a
new environment.

"Author" refers to any designer, engineer, programmer, technical
writer or other person who contributed to the Font Software.

PERMISSION & CONDITIONS
Permission is hereby granted, free of charge, to any person obtaining
a copy of the Font Software, to use, study, copy, merge, embed, modify,
redistribute, and sell modified and unmodified copies of the Font
Software, subject to the following conditions:

1) Neither the Font Software nor any of its individual components,
in Original or Modified Versions, may be sold by itself.

2) Original or Modified Versions of the Font Software may be bundled,
redistributed and/or sold with any software, provided that each copy
contains the above copyright notice and this license. These can be
included either as stand-alone text files, human-readable headers or
in the appropriate machine-readable metadata fields within text or
binary files as long as those fields can be easily viewed by the user.

3) No Modified Version of the Font Software may use the Reserved Font
Name(s) unless explicit written permission is granted by the corresponding
Copyright Holder. This restriction only applies to the primary font name as
presented to the users.

4) The name(s) of the Copyright Holder(s) or the Author(s) of the Font
Software shall not be used to promote, endorse or advertise any
Modified Version, except to acknowledge the contribution(s) of the
Copyright Holder(s) and the Author(s) or with their explicit written
permission.

5) The Font Software, modified or unmodified, in part or in whole,
must be distributed entirely under this license, and must not be
distributed under any other license. The requirement for fonts to
remain under this license does not apply to any document created
using the Font Software.

TERMINATION
This license becomes null and void if any of the above conditions are
not met.

DISCLAIMER
THE FONT SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO ANY WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT
OF COPYRIGHT, PATENT, TRADEMARK, OR OTHER RIGHT. IN NO EVENT SHALL THE
COPYRIGHT HOLDER BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
INCLUDING ANY GENERAL, SPECIAL, INDIRECT, INCIDENTAL, OR CONSEQUENTIAL
DAMAGES, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF THE USE OR INABILITY TO USE THE FONT SOFTWARE OR FROM
OTHER DEALINGS IN THE FONT SOFTWARE.
```

### `vendor/llama.xcframework`

- purpose: packaged `llama.cpp` runtime used by `mere.run text code` and `mere.run api serve`
- upstream project: [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)
- pinned upstream commit: `4988f6e866057afd130c1515ecef0c9bab9a15f8` (`Add arch support for cohere2-MoE (#24260)`, 2026-06-13)
- rebuild note: regenerated from a neutral temporary checkout using the upstream `build-xcframework.sh` script; see [`scripts/rebuild_llama_xcframework.sh`](./scripts/rebuild_llama_xcframework.sh)
- local modification: upstream `dSYMs` debug-symbol bundles are not vendored, and the matching `DebugSymbolsPath` entries are removed from `Info.plist`
- license: MIT

```
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### WeeTodd MiniMax-H3 MPP projection research

- purpose: the lab-only BF16 Metal Performance Primitives projection shader
  structure and measured H3 tile choices were adapted from
  [`wee-todd/WeeTodd-Nodes`](https://github.com/wee-todd/WeeTodd-Nodes) at
  commit `e5b0e014db1abe4c86fedc195d12dfcd18562042` and translated to Swift/MLX
- distribution boundary: no WeeTodd model weights, runtime package, or Python
  source files are vendored or linked; the adapted primitive remains outside
  production dispatch until mere.run's exactness and benchmark gates qualify it
- license: Apache License 2.0

```text
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
```

### `vendor/mlx-swift_Cmlx.bundle`

- purpose: bundled MLX Metal shader resources used by MLX-backed runtime paths
- source project: [`sawfwair/mlx-swift`](https://github.com/sawfwair/mlx-swift),
  based on upstream [`ml-explore/mlx-swift`](https://github.com/ml-explore/mlx-swift)
  0.32.3
- pinned package revision: `c10dd6afe7d0923e2dfc9e8eeeeb6828b26b6fc9`
- embedded MLX revision: `496e352598a1efe5fdb40914ddf71dc88c394d6c`
- owned host-dispatch patch: `scripts/patches/mlx-m5-affine-q8-nax.patch`.
  The build helper applies the verified patch to preserve generation-17
  affine Q8 NAX dispatch. Released Qwen4 also selects qualified
  generation-17 affine Q4/group-64 kernels when it builds its graph.
- embedded C bindings: [`sawfwair/mlx-c`](https://github.com/sawfwair/mlx-c),
  revision `030f64b75329d13f9621a93485e017de864026cf`, based on upstream
  `ml-explore/mlx-c` revision `57731b00e8bed710e0750e7356da9f18f8eb3e20`;
  MIT license
- incorporated upstream MLX v0.32.5 revision:
  `cfc675e9e59cb6ee29a647cf8fe87ef844eff879`
- generated-kernel and required core AOT source SHA-256:
  `461976ae21316570ecc2ac154423938bf293adc414b7224f6d17a26ab0999fdc`
- build compatibility: Metal Shading Language 3.2, macOS deployment target 15.0
  for compilation and linking; rebuilt for macOS 15 support
- license: MIT

```
MIT License

Copyright (c) 2023 ml-explore

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### `vendor/magentart.xcframework` and `vendor/magentart3.xcframework`

- purpose: native Magenta RealTime on Apple Silicon macOS. These frameworks serve
  RT2 music generation and realtime streaming and RT3 audio accompaniment
  through `mere.run music accompany`.
- upstream project: [`magenta/magenta-realtime`](https://github.com/magenta/magenta-realtime)
- RT2 source revision: `51836beddf5fbb33636830efd919884f40ef56c5`, built with
  [`scripts/rebuild_magentart_xcframework.sh`](./scripts/rebuild_magentart_xcframework.sh)
- RT3 source revision: `adac8156e32696298a608349cbe8e8232fcef6c1`, built with
  [`scripts/rebuild_magentart3_xcframework.sh`](./scripts/rebuild_magentart3_xcframework.sh)
- code license: Apache License 2.0
- model weights: [`google/magenta-realtime-2`](https://huggingface.co/google/magenta-realtime-2),
  revision `010aa0dcb0dfd27b24f0ad07b4dad63e8f9521cc`, and
  [`google/magenta-realtime-3`](https://huggingface.co/google/magenta-realtime-3),
  revision `d432ee581d834114ee99e1b11cca1b1d91f5b61b`, Creative Commons Attribution 4.0 International
- native build components: [MLX v0.31.1](https://github.com/ml-explore/mlx/tree/v0.31.1)
  for RT2 and [MLX v0.32.1](https://github.com/ml-explore/mlx/tree/v0.32.1) for RT3
  (MIT, copyright © 2023 Apple Inc.), [SentencePiece v0.2.0](https://github.com/google/sentencepiece/tree/v0.2.0)
  (Apache License 2.0), and [TensorFlow Lite v2.21.0](https://github.com/tensorflow/tensorflow/tree/v2.21.0/tensorflow/lite)
  (Apache License 2.0)
- Native runtime distribution: `mere.run model pull` downloads the pinned
  library and one matching `Resources/mlx.metallib` per runtime. The source
  XCFrameworks store matching `mlx.metallib` and `default.metallib` files in
  Git LFS for rebuilding and publishing. The shader SHA-256 is
  `8a3a3b6c8b433adc2201f59e417619a6351e55d848ff23559803bab59a543a99` for RT2
  and `f8687ada60ab28d6512c2a0fb5ad0448d9533ff420f787130849461a6353aae2` for RT3.

The Apache License 2.0 text for the Apache-licensed components appears in
[YuE2 source license](#yue2-source-license). The MLX license text follows.

```text
MIT License

Copyright © 2023 Apple Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

```
Copyright 2026 Google LLC

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
```

### `vendor/ds4`

- purpose: packaged DeepSeek V4 Flash runtime used by the premier setup-agent tier
- upstream project: [DwarfStar (`antirez/ds4`)](https://github.com/antirez/ds4)
- pinned upstream commit: `ee7e8405232c8971000cc7ba2b945b00bf6d20d3`
- bundled Iris image decoders: MIT, copyright (c) 2026 Salvatore Sanfilippo;
  full notice: [`vendor/ds4/IRIS-LICENSE`](./vendor/ds4/IRIS-LICENSE)
- rebuild note: regenerated with [`scripts/rebuild_ds4.sh`](./scripts/rebuild_ds4.sh)
- Linux packaging: native executables staged through `MERERUN_DS4_LINUX_BIN_DIR`
  use the same upstream pin and include both `LICENSE` and `IRIS-LICENSE`.
- license: MIT

```
MIT License

Copyright (c) 2026 The ds4.c authors
Copyright (c) 2023-2026 The ggml authors
Copyright (c) 2023 DeepSeek

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## ACE Music V1 Flash native music runtime

- Reference source: [ACE Music V1 Flash](https://github.com/ACE-Music/ACE-Music-V1-Flash/tree/6306d0472ba8d428ebc0b2f7b1be8683edd108f0), Apache License 2.0, copyright 2026 TimeDomain, Inc.
- Native adaptations: `Sources/MereRunMusic/ACEMusic/` and `Sources/MereRunQwenModel/Q35ACEMusic*.swift`. The CLI bundles the upstream prompt examples in `Sources/MereRunCLI/Resources/ACEMusicExamples.json`.
- DSpark reference source: [mlx-dspark 0.21.3](https://pypi.org/project/mlx-dspark/0.21.3/).
- The spectral decoder architecture incorporates [EAR_VAE2](https://github.com/Eps-Acoustic-Revolution-Lab/EAR_VAE2/tree/a0a2f6537037e86391c63e72915913c3d1c4d2ce), Apache License 2.0, as attributed in the upstream ACE Music distribution. The Apache License 2.0 text appears in the YuE2 notice below.
- ACE Music v1 Flash is licensed under the ACE Music v1 Flash Community License Agreement, Copyright © 2026 TimeDomain, Inc. All Rights Reserved. The model weights are downloaded separately under [that agreement](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE).

## YuE2 native music runtime

- Source: [multimodal-art-projection/YuE](https://github.com/multimodal-art-projection/YuE),
  revision `1116bea76032bee5668e5f097294d082fa0b84f0`
  (original numerical fixtures: `0edaf2f4053ef4731334b8329834b107977f9637`).
- Native adaptations: `Sources/MereRunCore/YuE2/`, covering the text protocol,
  transformer, sampling, acoustic flow, and VAE decoder.
- First-party code: Apache License 2.0, copyright (c) 2026 the YuE2 authors.
- Oobleck and SnakeBeta derive from stable-audio-tools revision
  `a6ae0cdf8b2eb1567a4b42ceadddec3712d99d45` and retain the MIT notices below.
- Random-weight test fixtures in `Tests/MereRunCoreTests/Fixtures/YuE2/`
  were generated from that source and contain no trained weights.
- YuE2-3B and standard VAE weights are separately downloaded under CC BY-NC 4.0.
  They are not bundled with this repository.

## SheetSage2 native transcription

- Architecture and inference reference: `m-a-p/SheetSage2` revision
  `b83c3d79a6d98bcffaf8f9ed112c90aa887887bc`, and its specified MERT2 parent
  `d8ba1c745e733b3908ce6ad16ebeb17ac7600a42`.
- Native implementations of the published encoder, adapter, and decoder equations
  live in `Sources/MereRunSheetSageModel/`. Core owns window orchestration and
  native ABC export.
- BART's reference implementation is part of Hugging Face Transformers under
  Apache License 2.0. The Apache text appears in this file's YuE2 notice.
- The independent random-weight CPU fixtures contain no released model weights.
  Their source hashes and library versions are recorded in
  `Tests/SheetSage2RuntimeTests/Fixtures/provenance.json`.
- SheetSage2 and MERT2 weights are downloaded separately under CC BY-NC 4.0.
  Rendering assets, browser automation, and soundfonts are not included.

### YuE2 source license

```text

                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS

   APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice, with the fields enclosed by brackets "[]"
      replaced with your own identifying information. (Don't include
      the brackets!)  The text should be enclosed in the appropriate
      comment syntax for the file format. We also recommend that a
      file or class name and description of purpose be included on the
      same "printed page" as the copyright notice for easier
      identification within third-party archives.

   Copyright [yyyy] [name of copyright owner]

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
```

### Oobleck / stable-audio-tools

```text
MIT License

Copyright (c) 2023 Stability AI

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### SnakeBeta / BigVGAN

```text
MIT License

Copyright (c) 2022 NVIDIA CORPORATION.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Tencent Hunyuan AuK

The native AuK model implementation under `Sources/MereRunAudioModels/AuK` and
`Sources/MereRunCore/AuKGenerator.swift` adapts the original and MLX inference
code from [Tencent-Hunyuan/AuK](https://github.com/Tencent-Hunyuan/AuK), revision
`6943a1e967409e8c73139a7a345f2a611cfb3dd6`.

Tencent is pleased to support the open source community by making Auk:  An Open-Source Foundational Model for Speech Generation and Editing available.

Copyright (C) 2026 Tencent.  All rights reserved.

Auk:  An Open-Source Foundational Model for Speech Generation and Editing is licensed under the MIT.

For the avoidance of doubt, Auk:  An Open-Source Foundational Model for Speech Generation and Editing refers solely to training code, inference code, parameters, and weights made publicly available by Tencent in accordance with MIT.


Terms of the MIT:
--------------------------------------------------------------------
Permission is hereby granted, free of charge, to any person obtaining
a copy of this software and associated documentation files (the
"Software"), to deal in the Software without restriction, including
without limitation the rights to use, copy, modify, merge, publish,
distribute, sublicense, and/or sell copies of the Software, and to
permit persons to whom the Software is furnished to do so, subject to
the following conditions:

The above copyright notice and this permission notice shall be
included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

## Kandinsky ImageSR 2.0

The Swift/MLX runtime follows Kandinsky Lab's
[MIT-licensed reference pipeline](https://github.com/kandinskylab/kandinsky-image-sr/blob/908daa1a26cf942b1ecb06a0b02cab5776e39bb6/LICENSE)
and Hugging Face Diffusers' Apache-2.0 Kandinsky transformer.
Copyright (c) 2026 kandinskylab and gen-ai-team. The official MIT-licensed
checkpoint includes the Apache-2.0 FLUX.1-schnell VAE.

## Qwen Image 2.1 native model implementation

`Sources/MereRunImageModels/QwenImage21/` implements the transformer and RGBA
VAE described by the Qwen Image 2.1 Diffusers implementation. The reference
files are `transformer_qwenimage21.py` and `autoencoder_kl_qwenimage21.py` from
[huggingface/diffusers](https://github.com/huggingface/diffusers/tree/8d3c30bfda9b511c00992f40cff4170a5502814d),
commit `8d3c30bfda9b511c00992f40cff4170a5502814d`.

Turbo pipeline-configured sampling and static flow scheduling follow
`pipeline_qwenimage21.py` and `scheduling_flow_match_euler_discrete.py` at
Diffusers commit `da1d3829cf08d4f329b526d89e17cc035c049d8d` (PR #14950), also
under Apache-2.0. The separately downloaded Turbo weights retain the Qwen
Research License and require explicit acceptance. Checked-in Turbo fixtures
contain public configurations and tensor header schemas, not weight payloads.

Copyright 2026 Qwen-Image Team, The HuggingFace Team. All rights reserved.
The upstream reference code is licensed under the Apache License, Version 2.0.
A copy is bundled at
`Sources/MereRunCore/Resources/ModelLicenses/QwenImage21-Diffusers-LICENSE`.
The Swift implementation changes the execution backend, tensor layouts, loading,
and cache ownership. The tiny random numerical fixtures are generated by
`scripts/validation/qwen-image-21-reference.py`; they contain no model checkpoint
weights.

The separately downloaded Qwen Image 2.1 checkpoint is governed by the Qwen
Research License Agreement, rather than the source-code license. Its managed
catalog entry pins the license and requires explicit acceptance before pull.
Qwen is licensed under the Qwen RESEARCH LICENSE AGREEMENT, Copyright (c) 2026
Hangzhou Tongyi Laboratory Technology Co., Ltd. All Rights Reserved.

## Breeze TTS 2 native speech synthesis

`Sources/AudioBreezeTTSModel/BreezeTTSConfig.swift`,
`BreezeTTSTextEncoder.swift`, `BreezeTTSModules.swift`, and parts of
`BreezeTTSModel.swift` adapt the Swift/MLX implementation from
[Blaizzy/mlx-audio-swift](https://github.com/Blaizzy/mlx-audio-swift/tree/01dec7c9bdce3088a6b6b7ab9f2e403458195efb/Sources/MLXAudioTTS/Models/BreezeTTS).
Copyright (c) 2025 Prince Canuma. The source is licensed under MIT; its
license text is included in the MIT notices above. The architecture was also
checked against [BreezeBlue's Apache-2.0 inference source](https://github.com/breezeblue-ai/breeze-tts/tree/008f769016b0a24711becd7a4925030bc93f608c).

The [BreezeBlue/Breeze-TTS-2 checkpoint](https://huggingface.co/BreezeBlue/Breeze-TTS-2/tree/3e28c5151381a722f1d8661b4118c298caa77aa4)
is downloaded separately. Its weights, derivative checkpoints, and self-hosted
outputs are governed by the BreezeBlue Research and Non-Commercial License,
independently of the Swift and Python source licenses. No checkpoint weights
are bundled here.

## Clairic native extraction implementation

- model and slot protocol: [Cloudflare/clairic-flash](https://huggingface.co/Cloudflare/clairic-flash/tree/36ad68b999560f56b57ef16a22180f8cb83c6d77) and [Cloudflare/clairic](https://huggingface.co/Cloudflare/clairic/tree/2c161be5cc71bacd6605b99a8c07547e58cfa434), Apache-2.0
- local code: `Sources/MereRunCore/Clairic` and `Sources/MereRunQwenModel/ClairicGrammar.swift`
- license text: `licenses/clairic-APACHE-2.0.txt`

The Swift implementation adapts the release prompt text, the ordinary slot
protocol, and printed date and time normalization. Model weights are downloaded
separately.

## Clef native decision implementation

- source: [mlx-community/clef-4bit reference loader](https://huggingface.co/mlx-community/clef-4bit/blob/e0a23bd4406c15075b7473616429c46f3fd130a9/clef_mlx.py), publisher-declared Apache-2.0
- base model: [Cloudflare/Clef](https://huggingface.co/Cloudflare/clef)
- model artifacts: `mlx-community/clef-4bit`, revision `e0a23bd4406c15075b7473616429c46f3fd130a9`
- Clef 2 model, tokenizer, configuration fixtures, and schema reference from [`Cloudflare/clef-2`](https://huggingface.co/Cloudflare/clef-2/tree/0fe0dd34811ce7402715d7f37ea48ae3147394df), Apache-2.0.
- Flash model artifacts: [mlx-community/clef-flash-4bit](https://huggingface.co/mlx-community/clef-flash-4bit/tree/6822f0f244ee9e19df76908ba3302f7fe40ceea6), based on [Cloudflare/clef-flash](https://huggingface.co/Cloudflare/clef-flash), publisher-declared Apache-2.0
- local code: `Sources/MereRunQwenModel/ClefJointHead.swift`, `ClefJointLayers.swift`, and `Sources/MereRunCore/Clef`

The native port follows the reference schema layout, packed attention,
evidence routing, joint decoder, lexical prior, and SystemOne answer format.
The tiny synthetic fixtures under `Tests/MereRunCoreTests/Fixtures/Clef` are
generated by `scripts/fixtures/export-clef-reference.py`; no learned model
weights or Python runtime are bundled. The upstream license is retained in
`licenses/clef-APACHE-2.0.txt`.

## Laya native decision implementation

- source: [Convai Innovations Laya](https://github.com/NandhaKishorM/laya/tree/573e5b62696ba441230cd6be71d593331b5d23af), Apache-2.0
- encoder reference: [Hugging Face Transformers ModernBERT v5.0.0](https://github.com/huggingface/transformers/blob/v5.0.0/src/transformers/models/modernbert/modeling_modernbert.py), Apache-2.0
- model artifacts: [convaiinnovations/laya](https://huggingface.co/convaiinnovations/laya/tree/1c5edc17a7acd8701df6fc341c0d179f1c62c982), publisher-declared Apache-2.0
- local code: `Sources/MereRunLayaModel` and `Sources/MereRunCore/Laya`
- modifications: Swift/MLX port, typed ordered requests, bounded batching,
  strict tensor validation, explicit truncation and calibration metadata
- fixtures: seeded synthetic weights and reference outputs generated by
  `scripts/laya-reference.py`; no learned checkpoint weights are bundled

The upstream license text is retained in `licenses/laya-APACHE-2.0.txt`.
The model artifacts are downloaded separately. This implementation does not
execute the upstream Python package.

## Pillow RGB bicubic resampling

`Sources/MediaIO/MediaImageIO+Bicubic.swift`, used by Clef and FalconPerception, adapts the
separable RGB bicubic coefficient and 8-bit rounding algorithm from Pillow
12.3.0, [`src/libImaging/Resample.c`](https://github.com/python-pillow/Pillow/blob/12.3.0/src/libImaging/Resample.c).
The regression fixture is generated with Pillow 12.3.0. Pillow uses the MIT-CMU
license, reproduced below.

```text
The Python Imaging Library (PIL) is

    Copyright © 1997-2011 by Secret Labs AB
    Copyright © 1995-2011 by Fredrik Lundh and contributors

Pillow is the friendly PIL fork. It is

    Copyright © 2010 by Jeffrey 'Alex' Clark and contributors

Like PIL, Pillow is licensed under the open source MIT-CMU License:

By obtaining, using, and/or copying this software and/or its associated
documentation, you agree that you have read, understood, and will comply
with the following terms and conditions:

Permission to use, copy, modify and distribute this software and its
documentation for any purpose and without fee is hereby granted,
provided that the above copyright notice appears in all copies, and that
both that copyright notice and this permission notice appear in supporting
documentation, and that the name of Secret Labs AB or the author not be
used in advertising or publicity pertaining to distribution of the software
without specific, written prior permission.

SECRET LABS AB AND THE AUTHOR DISCLAIMS ALL WARRANTIES WITH REGARD TO THIS
SOFTWARE, INCLUDING ALL IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS.
IN NO EVENT SHALL SECRET LABS AB OR THE AUTHOR BE LIABLE FOR ANY SPECIAL,
INDIRECT OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES WHATSOEVER RESULTING FROM
LOSS OF USE, DATA OR PROFITS, WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE
OR OTHER TORTIOUS ACTION, ARISING OUT OF OR IN CONNECTION WITH THE USE OR
PERFORMANCE OF THIS SOFTWARE.
```

### Aleph Alpha Kolibri-1 native runtime

- The Kolibri attention, sigmoid MoE routing, and decoder arithmetic are derived
  from [`Aleph-Alpha/aleph-alpha-inference`](https://github.com/Aleph-Alpha/aleph-alpha-inference)
  at commit `049a6a7bd2405b27d6d280d256bd3d585191c7ae`, licensed under
  [Apache 2.0](https://github.com/Aleph-Alpha/aleph-alpha-inference/blob/049a6a7bd2405b27d6d280d256bd3d585191c7ae/LICENSE).
- Conversion tooling pins `Aleph-Alpha/Kolibri-1-BF16` revision
  `7a8f290e7858825c3cf5e4c447ba68345de9f1d3`. Large pretrained weights are
  downloaded separately and are not part of this repository.
- `Tests/KolibriRuntimeTests/Fixtures` contains independently generated,
  deterministic tiny synthetic weights and PyTorch reference outputs. It
  contains no pretrained Kolibri weights.

## Clef Omni native thinker

- model and decision reference: [Cloudflare/clef-omni](https://huggingface.co/Cloudflare/clef-omni/tree/0db1cd2607d76a7bdb2a382f659e7b313079f84b), Apache-2.0
- architecture reference: [Transformers Qwen3-Omni MoE, v5.10.2](https://github.com/huggingface/transformers/blob/v5.10.2/src/transformers/models/qwen3_omni_moe/modeling_qwen3_omni_moe.py), Apache-2.0
- local implementation: `Qwen3OmniConfiguration.swift`, `Qwen3OmniThinker.swift`, `Qwen3OmniVision.swift` in `Sources/MereRunQwenModel`, and the Omni operation/media/loading files in `Sources/MereRunCore/Clef`

The native Swift/MLX implementation follows Qwen3-Omni thinker attention,
expert routing, deep-stack visual injection, audio encoding, media positions,
and Clef joint schema scoring. The synthetic fixtures under
`Tests/MereRunCoreTests/Fixtures/ClefOmni` contain independently generated tiny
untrained weights, exported by `scripts/fixtures/export-clef-omni-reference.py`.
They contain no original checkpoint weights. The Apache-2.0 license is retained
in `licenses/clef-APACHE-2.0.txt`.

## LFM2.5 24B-A2B native integration

- checkpoint: [LiquidAI/LFM2.5-24B-A2B](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B/tree/1769516ac588c4c558089c94f27d96b0dc67b183)
- publisher license: LFM Open License v1.0; weights are downloaded separately
  after explicit license acknowledgement
- local code: the existing native Swift/MLX runtime in `Sources/MereRunCore/LFM2`
- changes: pinned managed-model metadata, declared context, reasoning defaults,
  and sigmoid MoE routing with selection-only expert bias and routed scaling
- no trained weights or tokenizer are bundled in this repository

## NVIDIA Nemotron 3.5 Decision

The native Swift/MLX implementation in `Sources/MereRunTextUtilities/NemotronDecision`
follows the [NVIDIA decision reference](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16)
and [NVFP4 release](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4/tree/ef1a265d1bb1cf78685ef48cf249a9e3e0b28535).
Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
The separately downloaded checkpoint includes its OpenMDW-1.1 LICENSE
and NOTICE with origin credits for Nemotron-Labs-Diffusion-8B and
Ministral-3-8B-Instruct-2512-BF16. Answer confidence follows the
[Transformers decision API](https://github.com/huggingface/transformers/tree/main/src/transformers/decision)
(Apache-2.0).

## D1 native decision implementation

- source: [LiquidAI/d1-3B](https://huggingface.co/LiquidAI/d1-3B/tree/da1fe36a861f24690f27f622dca1d8688503d113), revision `da1fe36a861f24690f27f622dca1d8688503d113`
- source: [LiquidAI/d1-omni-600M](https://huggingface.co/LiquidAI/d1-omni-600M/tree/414f8d6438174f5b2133a9c21a478fc42625e308), revision `414f8d6438174f5b2133a9c21a478fc42625e308`
- publisher license: LFM Open License v1.0, retained in `licenses/d1-LFM-OPEN-LICENSE.txt`
- local code: `Sources/MereRunD1Model` and `Sources/MereRunCore/D1`
- modifications: native Swift/MLX computation, ordered typed requests, local media decoding, serial per-question execution, strict checkpoint validation
- fixtures: seeded random weights and numerical outputs generated by `scripts/fixtures/export-d1-reference.py`; no trained model weights or original tokenizers are bundled

The native implementation follows the released LFM trunks, decision prompts,
option head, SigLIP2 vision projection, and FastConformer audio arithmetic.
Models are downloaded separately and require acknowledgement of the publisher's
custom license. The runtime does not execute upstream Python code. D1-3B also
uses the existing Pillow RGB bicubic resampler described above.

D1's uint8 image resampler follows PyTorch's antialiased separable filtering,
adaptive int16 coefficient precision, and intermediate clipping in
[`aten/src/ATen/native/cpu/UpSampleKernel.cpp`](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/cpu/UpSampleKernel.cpp).
The BSD license and contributor notices are retained in
`licenses/d1-resampling-PYTORCH-LICENSE.txt`. Pixel fixtures use PyTorch 2.14.1
and torchvision 0.29.1; the native path selects bicubic for D1-3B and bilinear
for omni.

## Whistle native speech recognition

- weights and vocabulary: [Cactus-Compute/whistle](https://huggingface.co/Cactus-Compute/whistle/tree/ca5287601bef25af26dcf2e1b2bdc0843a7c19e5), Apache-2.0
- shared architecture reference: [cactus-compute/needle](https://github.com/cactus-compute/needle), Apache-2.0
- local implementation: `Sources/AudioWhistleModel` and `Sources/AudioSTT/Whistle`
- modifications: native Swift/MLX computation and packed CQ2/CQ4 Metal operations,
  typed checkpoint validation, cached beam search, BPE keyword biasing, approximate
  word alignment, decoder-depth selection, and shared file/live transcription routing

The synthetic forward fixture contains deterministic untrained numerical outputs,
not checkpoint weights or an original tokenizer. Its independent audio-graph
reference is the public [Whistle WebGPU port](https://huggingface.co/spaces/mrfakename/whistle-webgpu).
No ONNX graph or Cactus executable is included or executed by the native runtime.
The publisher's Apache-2.0 license is retained in `licenses/whistle-APACHE-2.0.txt`.

## Fish Audio Realtime1-Mini

Built with Fish Audio. The native Swift implementation uses the
[ATD reference code](https://huggingface.co/fishaudio/realtime1-mini-atd/tree/86d58f08907d3c9f304eff936109f586516fb2d2)
(Apache-2.0) for the audio encoder, continuous feature extraction and turn
decoding, and the [vLLM-Omni Thinker frontend](https://github.com/vllm-project/vllm-omni/pull/12270)
for the whole-clip preprocessing conventions. The implementation uses MLX
and packs Thinker's routed experts to affine 4-bit weights in memory.
No upstream Python code or model weights are bundled.

The separately downloaded [ATD](https://huggingface.co/fishaudio/realtime1-mini-atd/blob/86d58f08907d3c9f304eff936109f586516fb2d2/LICENSE)
and [Thinker](https://huggingface.co/fishaudio/realtime1-mini-thinker/blob/ef956067ef3ec89fc59d9391719b5472854d8a59/LICENSE)
checkpoints use the Fish Audio Community License 1.1.

## DRAMA-3 architecture reference and model weights

The native DRAMA-3 graph follows the SGLang-Omni implementation at
`2cfb3b67becb437b70751defe37e63d3af4eedb0`, including prompt rows, codebook-MTP
conditioning, and causal DAC topology. Semantic sampling follows the corrected
main-token candidate range and nucleus boundary at
[`444001b0e7bbf0f87a344a13b86a63da21b70395`](https://github.com/sgl-project/sglang-omni/blob/444001b0e7bbf0f87a344a13b86a63da21b70395/sglang_omni/models/fishaudio_drama3/sampling.py).
SGLang-Omni is licensed
under Apache-2.0. Copyright the SGLang-Omni contributors. See
[the upstream license](https://github.com/sgl-project/sglang-omni/blob/2cfb3b67becb437b70751defe37e63d3af4eedb0/LICENSE).
The codec uses the Descript Audio Codec residual vector quantizer and Snake
activation topology. Descript Audio Codec is licensed under MIT; copyright
Descript, Inc. See [the DAC license](https://github.com/descriptinc/descript-audio-codec/blob/main/LICENSE).
No upstream Python implementation or model weights are bundled.

Built with Fish Audio. The separately downloaded
`fishaudio/drama-3@dd64a85cd82e9521f7202610ede97b367fc83946` weights and codec
are governed by the [Fish Audio Community License, Version 1.0](https://huggingface.co/fishaudio/drama-3/blob/dd64a85cd82e9521f7202610ede97b367fc83946/LICENSE).
The installer requires explicit acceptance. Standalone Q4 exports preserve the
license and include the required attribution and a modification notice.

### DRAMA-3 long-form speech and incremental decoding

The Swift text splitter, conversation history and causal decoder adapt the
[native SGLang-Omni MLX implementation](https://github.com/sgl-project/sglang-omni/tree/46d06d76c147679ce008bf0c5643367044aff900/sglang_omni_mlx/native/src)
(Apache-2.0, copyright the SGLang-Omni contributors). That implementation
credits [mlx-audio v0.6.2](https://github.com/Blaizzy/mlx-audio/tree/f6d5da9626bcdc5be6eccb3e7b79648548dd1b22)
for DRAMA-3 and the Fish S1 DAC codec.

MIT License

Copyright (c) 2024 Prince Canuma

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## EmbeddingGemma 2 Core ML runtime and preprocessing

`Sources/MereRunCoreMLModel/` contains tokenizer, image/audio decoding, bicubic
resampling, audio resampling, and log-mel feature extraction adapted from
[EverPaper/embeddinggemma-2-coreai](https://huggingface.co/EverPaper/embeddinggemma-2-coreai/tree/305fc2a96790d9343f38038aeca211dfca56d9a5/swift),
revision `305fc2a96790d9343f38038aeca211dfca56d9a5`.

Copyright 2026 Everpaper. Licensed under Apache-2.0. `LICENSE` and `NOTICE` in
the target directory retain the license text and upstream image-preprocessing
attributions, including ATen's bicubic resize arithmetic (BSD-3-Clause) and
Pillow's CMYK conversion formula (MIT-CMU). The Core ML graph adapter, typed geometry, table lookup, and ordered
input integration are implemented in this repository. Packed text prediction
adapts `EmbeddingGemma2Manager.swift` from
[FluidInference/FluidUse](https://github.com/FluidInference/FluidUse/tree/d278e17df85e39e8c21bb64a467da81c39576fcd),
revision `d278e17df85e39e8c21bb64a467da81c39576fcd`, under Apache-2.0.
The module's `LICENSE` and `NOTICE` retain this attribution and accompany the
macOS app in `Contents/Resources/ThirdPartyLicenses/EmbeddingGemma2/`.

The separately downloaded graph packages and BF16/FP16 tables come from
[FluidInference/embeddinggemma-2-coreml](https://huggingface.co/FluidInference/embeddinggemma-2-coreml/tree/3f978ddf92cac9aa07eb2dcf6eb36cf450f3dba4),
revision `3f978ddf92cac9aa07eb2dcf6eb36cf450f3dba4`, under the model card's
Apache-2.0 license. The source model is Google's EmbeddingGemma 2. These model
artifacts are not bundled with mere.run.

`scripts/model-conversion/embeddinggemma2_export_text.py` and
`embeddinggemma2_export_audio.py` adapt the same pinned EverPaper repository's
Apache-2.0 `export/eg2_text.py` and `export/eg2_audio.py`. The expanded Core ML
conversion replaces text attention with fused SDPA while retaining unit
attention scaling and the bidirectional 512-distance local mask. It supplies
token embeddings from the host, uses float32 long-input computation, and
exports 1K/2K/4K/8K text functions and a 30-second audio function. The original
Google checkpoint revision is `914f7f89142e33e77833254d9c9b90c3cef7303b`.
License and original modification notices remain in
`Sources/MereRunCoreMLModel/LICENSE` and `NOTICE`.

### Nemotron 3.5 Bolt native runtime and IQ2 codebook

- Model configuration and architecture reference:
  [`nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB),
  revision `96a5d63027ac013c8ef37fb438f3b4ec5fbd3ba6`.
- Model materials: OpenMDW-1.1. Copyright (c) 2026 NVIDIA CORPORATION &
  AFFILIATES. All rights reserved. The license is retained in
  `Sources/MereRunNemotronBoltModel/LICENSE.OpenMDW-1.1`.
- IQ2_XXS grid data: `ggml/src/ggml-common.h` from
  [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp), revision
  `b76b13379d3b7d67ab0bc424516bb6fd2522bd8e`. Copyright (c) 2023-2026
  The ggml authors. MIT license, retained in
  `Sources/MereRunNemotronBoltModel/LICENSE.ggml`.
- Integration: independent Swift/MLX execution of heterogeneous Mamba-2,
  attention, latent MoE, and C-RADIO blocks; original packed weight formats.
  The repository does not distribute the checkpoint weights.

## FLUX 3 Image Klein reference implementation

The native FLUX 3 transformer and sampling implementation follows Black Forest
Labs' reference code at
[`45e57c9fb06f9751cdced29a65c5d2171003be05`](https://github.com/black-forest-labs/flux-3-image-klein/tree/45e57c9fb06f9751cdced29a65c5d2171003be05).
The Swift implementation changes the tensor backend to MLX, processes one sample
per call, omits unobserved phantom reference tokens, and loads the original BF16
tensor names with strict shape checks. The reference code is Apache-2.0; its
license is preserved in `Sources/MereRunCore/Resources/ModelLicenses/Flux3-Klein-Code-LICENSE`.

The model weights use the separate FLUX Kommunity License v1.0, preserved in
`Sources/MereRunCore/Resources/ModelLicenses/Flux3-Klein-Weights-LICENSE.md`.
Managed downloads require explicit local acceptance and Hugging Face access.
The bundled Qwen3-VL text encoder uses Apache-2.0. The numerical test fixtures
contain synthetic weights, not pretrained model parameters.

## Bonsai 2.5 model pack

The optional `text-chat-bonsai-2-5-27b-2bit` model uses Prism ML's Apache-2.0
MLX pack at revision `aa432fd0e17612f6684e728d4d3c42b6656bcabb`. The pack
derives from Alibaba Cloud's Apache-2.0 Qwen3.8-27B. Managed pulls retain
Prism ML's `LICENSE` and `NOTICE.txt`.

Copyright 2026-present Prism ML, Inc. Created using Bonsai by Prism ML.
Qwen3.8-27B is copyright 2026 Alibaba Cloud.

## Bonsai 2 Small model packs

The optional Bonsai 2 Small 2B, 4B, and 9B managed models use Prism ML's
Apache-2.0 MLX packs derived from Alibaba Cloud's Apache-2.0 Qwen3.5 models.
The pinned source repositories and revisions are listed in
`docs/model-sources.md`. The configuration fixtures in
`Tests/MereRunCoreTests/Fixtures/Bonsai2Small/` come from those revisions;
`provenance.json` records their SHA-256 hashes and upstream weight identities.

Copyright 2026-present Prism ML, Inc. Created using Bonsai by Prism ML.
Qwen3.5: Copyright 2026 Alibaba Cloud.

Managed pulls retain the upstream `LICENSE` and `NOTICE.txt` files. No model
weights or upstream Python runtime are bundled in this repository. The Swift
tied output implementation follows the signed Hadamard and affine packed
weight contract documented by the packs' `runtime/runtime.py`.

## Recursive Flint architecture and metadata

The native Swift/MLX Flint runtime follows the Apache-2.0 architecture published
by Recursive in `RecursiveSI/flint` at
`2a247be0c0aec895ccb0ac7ca92229ec6df37288` and `recursive-oss/rec` at
`e53663b262af4cb1ca498e596ca8b1a2d79e0800`. The checkpoint's SGLang model
builds on SGLang (Copyright 2023-2024 SGLang Team, Apache-2.0). No SGLang,
FlashAttention, or Python runtime code is executed by this integration.

The published BF16 and INT4 configuration files are retained as test fixtures.
INT4 artifact hashes come from Recursive's `flint-int4.json` manifest at
`RecursiveSI/flint-int4@3b93f9053b530488405ae9fca51d4900d6ce21f0`.
The small arithmetic checkpoints and scalar reference outputs are generated
for this repository and contain no released model weights.

## Gradium Phonon

`Sources/AudioPhononModel/PhononLayers.swift`, `PhononFlow.swift`,
`PhononMimi.swift`, `PhononTextPlanner.swift`, and generation policy in `PhononModel.swift` adapt algorithms
from Gradium's [xn-ptts](https://github.com/gradium-ai/xn-ptts/tree/49b9033e44ab0fbb935973eca3213757644d1bbb)
at commit `49b9033e44ab0fbb935973eca3213757644d1bbb`, under its MIT license.

Permission is hereby granted, free of charge, to any
person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the
Software without restriction, including without
limitation the rights to use, copy, modify, merge,
publish, distribute, sublicense, and/or sell copies of
the Software, and to permit persons to whom the Software
is furnished to do so, subject to the following
conditions:

The above copyright notice and this permission notice
shall be included in all copies or substantial portions
of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF
ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED
TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A
PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT
SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR
IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE SOFTWARE.

The managed `gradium/phonon-31m-en` checkpoint at
`92741c5b07d085ff840e26fea8ce43110b87852f` distributes its weights, tokenizer,
and bundled voice under Apache-2.0. The tokenizer and config fixtures in
`Tests/AudioPhononModelTests/Fixtures` are from that revision. The 40m gated
CC-BY-NC checkpoints are not included. Model assets are downloaded separately.

### Nemotron 3.5 Transcribe native runtime

- Managed INT4 default: [`Sawfwair/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-MLX-4bit`](https://huggingface.co/Sawfwair/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-MLX-4bit),
  revision `c20414875a76f4b9de213a4a084c9731069a29b3`, derived from the NVIDIA
  source below under OpenMDW-1.1. Published artifacts retain upstream licenses,
  model card, notices, modification details, and qualification receipts.
- Model: [`nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B),
  revision `ef905575a106fdad904f3b0ce661dccad654607d`, NVIDIA Corporation.
- Model configuration and tensor inventory: OpenMDW-1.1, reproduced under
  `Sources/AudioNemotronTranscribeModel/Resources/` and the runtime test fixtures.
  License: `Sources/AudioNemotronTranscribeModel/LICENSE.OpenMDW-1.1`.
- Architecture references: NVIDIA-NeMo/Speech revision
  `1c1b25339ca2b31794ba4b299a5ea6a2c83c64b5`, specifically the Transformer
  encoder, Parallel Expert Encoder, SALM chunking, and Nemotron 3.5 prompt
  formatter, published under Apache-2.0. Native arithmetic is implemented in
  Swift/MLX and reuses the repository's Mamba-2 recurrence and Nemotron
  Sortformer branch. The scalar qualification fixture is independently
  calculated by `scripts/reference-parity/nemotron_transcribe_reference.py`.
- Runtime downloads retain the upstream license and third-party notices;
  checkpoint weights are not redistributed in this source repository.
  The local routed-expert affine INT4 converter retains these notices and
  model licenses in its derived artifact and records source/output hashes.

## IDOL native runtime and synthetic fixtures

The native IDOL layers in `Sources/MereRunImageModels/Idol/` adapt
[speridlabs/idol-sdk](https://github.com/speridlabs/idol-sdk) at
`4702a7f00850e34b6e83a2170cc123c3e9570744` under Apache-2.0. The upstream
denoiser also credits the Wan and Hugging Face teams (Copyright 2025). The
upstream license is preserved in
`Sources/MereRunCore/Resources/ModelLicenses/Idol-Code-LICENSE`.

`Tests/ImageRuntimeTests/Fixtures/Idol/` contains synthetic tensors and expected
outputs generated with that implementation. It contains no pretrained model
weights. The released IDOL checkpoint is separately pinned to Hugging Face
revision `2731c2291fc65a797c5cb627a5e5526fc1490902`. DINOv3 H+ and the
FLUX.2-dev VAE remain separate, gated model dependencies governed by their
publishers' terms; this repository does not redistribute those weights.

The native BiRefNet implementation in `Sources/MereRunImageModels/Idol/` also
adapts the pinned SDK's Swin-L, multiscale, deformable ASPP, and decoder
implementation under the same Apache-2.0 license. The reduced BiRefNet
fixtures contain synthetic weights. Native IDOL Lanczos resampling follows
Pillow's fixed-point algorithm and premultiplied RGBA conversion, under the
Pillow MIT-CMU notice already recorded in this file. Qualification renders
show model outputs from the pinned SDK's public submarine and strawberry
examples; they contain no model weights.


### MiniMax-H3-Image reference architecture

The native H3-Image implementation follows the original checkpoint configuration
and the MiniMax/Hugging Face Diffusers transformer and image VAE at commit
`f598e6e6a99528858b962c1399c45b59a6c25484`:

- <https://github.com/huggingface/diffusers/blob/f598e6e6a99528858b962c1399c45b59a6c25484/src/diffusers/models/transformers/transformer_minimax_h3_image.py>
- <https://github.com/huggingface/diffusers/blob/f598e6e6a99528858b962c1399c45b59a6c25484/src/diffusers/models/autoencoders/autoencoder_kl_minimax_h3_image.py>

Copyright 2026 The MiniMax and HuggingFace Teams. All rights reserved.
The reference implementation is licensed under the Apache License, Version 2.0:
<https://www.apache.org/licenses/LICENSE-2.0>. The test-only fixture generator
verifies source hashes and executes these upstream classes on synthetic weights.

The model checkpoint is separately licensed under the MiniMax-H3-Image Community
License Agreement, available in the pinned official model repository:
<https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/492fd8c4eca666f1085f57e30738c1e0d86b3439/LICENSE>.
Checkpoint files are not bundled with mere.run. Managed installation retains
the upstream license and requires explicit acceptance.

## Inkling 2 architecture and template

`Sources/MereRunInkling2Model` implements equations from the Hugging Face
Transformers Inkling 2 reference (copyright 2026 The HuggingFace Team), under
Apache License 2.0:
<https://github.com/huggingface/transformers/tree/main/src/transformers/models/inkling2>.
`Tests/MereRunCoreTests/Fixtures/Inkling2/chat_template.jinja` and the published
configuration and tensor metadata in `Tests/Inkling2RuntimeTests/Fixtures` come
from Thinking Machines Lab’s `thinkingmachines/Inkling-2-Small` checkpoint,
revision `aac974122acd33ddb0d3e1f54433a9c5dd2249ce`, under Apache License 2.0.
The Apache License 2.0 text appears in this file’s YuE2 notice.

### Ming Image layer decomposition

The Swift runtime in `Sources/MereRunMingModel/` adapts
[ming-image-swift](https://github.com/xocialize/ming-image-swift/tree/d20b200a6ebc16100173079d158ca308d800b249)
by Xocialize under the [MIT license](licenses/MingImageSwift-LICENSE).
`MingExactConv.swift` adapts
[mlx-exact-conv-swift 0.1.1](https://github.com/xocialize/mlx-exact-conv-swift/tree/0.1.1)
under [Apache 2.0](licenses/MLXExactConv-LICENSE).
The [Ming Image 0.2 Design Layer weights](https://huggingface.co/inclusionAI/Ming-Image-0.2-Design-Layer)
are published by inclusionAI under MIT.
