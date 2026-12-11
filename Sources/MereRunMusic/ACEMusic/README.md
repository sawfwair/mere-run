# ACE Music V1 Flash

This runtime implements prompt-to-song generation in Swift and MLX against
[ACE Music](https://acemusic.ai) source revision
[`6306d047`](https://github.com/ACE-Music/ACE-Music-V1-Flash/tree/6306d0472ba8d428ebc0b2f7b1be8683edd108f0)
and [checkpoint revision `5d871e9`](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/tree/5d871e9).

The language model visits the shared Qwen3.5 core twice with independent
caches and an orthogonal input write at each loop boundary. The runtime
quantizes the released BF16 language model and the DiT's text towers to
group-64 affine 4-bit weights. The renderer runs the BF16 DiT, including the
six refiner layers, with a 15-interval Adams–Bashforth solver and midpoint
startup. The stereo decoder reconstructs 48 kHz audio from the predicted
spectra. The acoustic stage stitches successive render windows with 256
frames of overlap and decodes on its own end-aligned chunk grid.

The runtime supports staged rendering and stable incremental PCM. A session
retains the exact request, confirmed music tokens, sampler cursor, cached
latent and PCM windows, and ABC score. Retakes preserve the prior PCM at the
cut and condition the next window on the retained latents. The optional
released DSpark companion proposes tokens for the plan, score, and music.
The looped target verifies each proposal against its sampling distribution.
Guidance, solver, steps, and sampling controls are request-scoped.

The released weights are separately obtained under the
[ACE Music V1 Flash Community License Agreement](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE).
