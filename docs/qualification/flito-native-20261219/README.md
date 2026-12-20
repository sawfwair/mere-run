# FLiTo on an Apple M5 Max

All three [Apple FLiTo checkpoints](https://huggingface.co/apple/FLiTo/tree/b84cb6fe868b9724c27b9c832dccd743c9af7d9a) ran through the native Swift and MLX `vision image-to-3d-flito` command. This is a local comparison on one 40-core GPU Mac with 128 GiB of unified memory. Apple's [research model license](https://huggingface.co/apple/FLiTo/blob/main/LICENSE) applies to the weights.

**Start with 1-step for fast previews. For a second reconstruction, try 4-step DMD and compare the hidden surfaces.**

The 1-step model was fastest in all 24 matched trials. DMD gave the best mean silhouette overlap on the two photographed objects and ran faster than MF in every pair. The result depended on the subject. The dinosaur favored DMD and the temple favored 1-step. Peak process footprint differed by less than 18 MiB across the three models. MF had the highest average overlap on the synthetic set after we adjusted camera distance using each input mask.

![Original objects and full native predictions at matching angles, including the reverse of the robot](./matched.webp)

The first column follows the same camera as the predictions for the three original objects. For the gold camera, it stays on the supplied image. The sample seed is 42. The panels show every Gaussian in the file. Studio's interactive preview can subsample large models.

## Time and memory

| Variant | Median CLI | P95 CLI | Median sampler | Peak footprint | Peak RSS | Peak MLX |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1-step | 4.03 s | 4.48 s | 1.09 s | 2.83 GiB | 3.80 GiB | 2.297 GiB |
| 4-step MF | 6.74 s | 7.91 s | 3.59 s | 2.83 GiB | 3.80 GiB | 2.298 GiB |
| 4-step DMD | 5.75 s | 6.32 s | 2.80 s | 2.85 GiB | 3.44 GiB | 2.302 GiB |

Each row covers 24 fresh processes on macOS 27.2.1, arm64 release, Swift 6.4.4. We ran one warm-up per student, then all 72 trials while holding the machine's shared inference lock exclusively. No timed trial waited on machine admission. We used all six orders of the three students for each subject so every variant appeared first, second and third twice. We left the filesystem cache warm. A cold first launch can take longer.

- **CLI** spans process start through exit, including model lookup, hash verification, loading, input preparation, inference, writing and hashing the PLY, and the JSON manifest. The P95 uses linear interpolation across 24 samples.
- **Sampler** spans the sampling progress message through the start of LiTo structure decoding, including loading the EMA weights. The interval includes CPU and GPU work.
- **Peak footprint** and **peak RSS** are the largest values of each counter reported by macOS `/usr/bin/time -l` across those runs, divided by 2³⁰. RSS includes resident mappings. macOS accounts for the process footprint separately.
- **Peak MLX** is the largest active allocation reading from separate instrumented runs on the four inputs at seed 42. All 12 prepared images and PLYs matched the corresponding CLI files by SHA-256. These memory measures overlap. They cannot be summed or used to infer the minimum machine configuration.

Using the end-to-end medians, DMD added 1.72 seconds and MF added 2.71 seconds over 1-step. Median time before input preparation was 1.98 s, 1.99 s and 1.82 s for 1-step, MF and DMD respectively. Each process checks the installed files before generating. Median PLY sizes were 135.6, 132.3 and 145.6 MiB in the same order.

## Reconstruction quality

We used the original [robot](./inputs/robot.png), [armchair](./inputs/chair.png) and [toy plane](./inputs/plane.png) plus an [opaque generated camera](https://github.com/sawfwair/mere-run/blob/3e90ca34957ce6b1a00d0fe8dff4a7061b151ef2/docs/public/qualification/flux3-klein-native-2026-10-15/camera-1024-s42.png). Native framing used alpha on the first three and Apple Vision on the camera. Each model received the same prepared pixels, with seeds 42, 17, 123, 1009, 2026 and 7777. The input-view comparison includes the camera. It has no ground truth from other angles.

| Variant | Input IoU | Input RGB error | Unseen IoU | Unseen RGB error | Adjusted unseen IoU | Adjusted RGB error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1-step | 95.0% | 17.5 | 80.5% | 46.7 | 80.4% | 47.1 |
| 4-step MF | 88.2% | 28.7 | 77.5% | 48.6 | 83.2% | 40.2 |
| 4-step DMD | 92.3% | 24.5 | 81.5% | 43.3 | 81.8% | 42.6 |

Silhouette overlap is intersection over union (IoU) at alpha ≥ 128 of 255. Higher is better. RGB error is mean absolute error per channel on the union of foreground pixels, composited on gray 224, on a 0–255 scale. Lower is better. Each view has equal weight. Neither measure establishes that hidden details are correct.

For each synthetic object and seed we rendered the full degree-three PLY with Studio's Metal renderer at 640 × 640. We compared the input angle with the prepared image and seven held-out angles (45° to 315° in 45° steps) with independent ray traces. The fixed camera uses the original field of view and the reference scene normalized to a maximum absolute coordinate of one. A second pass adjusted only distance, within 24% of nominal, by maximizing observed silhouette overlap at 320 pixels. We held that distance fixed for all unseen views. Each variant has 24 input comparisons and 126 held-out comparisons.

| Fixed views | Robot IoU | Chair IoU | Plane IoU | Most overlap | Lowest RGB error |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1-step | 86.3% | 80.7% | 74.3% | 4 / 18 | 3 / 18 |
| 4-step MF | 81.1% | 69.4% | 82.0% | 2 / 18 | 4 / 18 |
| 4-step DMD | 70.3% | 87.5% | 86.6% | 12 / 18 | 11 / 18 |

The last two columns count first-place finishes across 18 object and seed pairs, averaging the seven held-out views of each pair.

**Framing changed the ranking.** At the original camera distance, DMD had the highest average unseen IoU and the lowest average RGB error. With distance fitted to the input alone, MF led on both. The largest change came from the armchair. Moving the virtual camera 5–13% closer to MF's reconstruction raised its mean unseen armchair IoU from 69.4% to 87.4%. This only changes the evaluation camera.

On the robot, 1-step had the best silhouette overlap yet put a dark display on the back of the head at all six seeds. Two showed cyan eye marks. The reference has a plain back and a vent on the torso. Neither four-step variant reliably recovered both details. This is a visual observation from the six rear renders.

### Photographs of physical objects

We ran a separate 36-trial study on [Middlebury's DinoSparseRing and TempleSparseRing](https://vision.middlebury.edu/mview/data/). One calibrated photo of each object went to the model, with 15 further photographs per object reserved for scoring. Six seeds give 180 held-out comparisons per variant on **two** physical objects. The rows are repeated measurements of those objects. They do not measure accuracy on a general population.

| Variant | Fixed IoU | Adjusted IoU | Dinosaur adjusted | Temple adjusted | Two-object mean by seed |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1-step | 63.2% | 68.8% | 65.2% | 72.5% | 67.6%–71.2% |
| 4-step MF | 63.8% | 69.2% | 67.6% | 70.8% | 63.9%–74.8% |
| 4-step DMD | 65.4% | 71.9% | 74.7% | 69.0% | 70.2%–73.8% |

We used `dinoSR0010.png` and `templeSR0016.png` with `--already-framed`. The published pinhole camera matrices and bounding boxes supplied the object center, normalization and view rotations. We rectified the images and estimated masks from the dark background. The dinosaur mask uses green ≥ 27. The temple uses red ≥ 64, green ≥ 41 and red minus blue > 10. A morphological opening and small-component cleanup reduced noise. Shadows and thin parts can still affect the masks.

For the adjusted column, we fitted one distance multiplier from the **input mask only** at 320 pixels (0.72–1.28, coarse 0.04 and fine 0.01 steps). We then reused that multiplier for every other camera. We scored valid sensor pixels on a wider 896-pixel canvas at the same pixel density as the 640-pixel input. No evaluated silhouette reached the outer boundary. We omitted color metrics because illumination varies. These results use calibrated foreground cutouts. The original photo timings are excluded because another workload shared the GPU.

DMD led on the dinosaur at all six seeds. The 1-step variant led on the temple on average. MF had the highest two-object mean at seed 42, but also the largest spread across seeds. DMD retained the best mean when we expanded or eroded the target masks by two pixels. Temple frames 1 and 11 are different photographs at effectively the same pose. Omitting frame 11 and weighting the two objects equally gives 68.7% for 1-step, 69.1% for MF and 71.7% for DMD.

Across both studies we checked 63,766,976 Gaussians in 108 PLY files. All parameter values were finite, centers and scales stayed inside the decoder's bounds, and the largest quaternion length error was below 0.000001.

Source credit goes to S. Seitz, B. Curless, J. Diebel, D. Scharstein and R. Szeliski, [*A Comparison and Evaluation of Multi-View Stereo Reconstruction Algorithms*](https://vision.middlebury.edu/mview/), CVPR 2006. This single-image experiment uses our own evaluation protocol.

## Compressed splats and meshes

We separately ran `--format both --mesh` at seed 42 on all six subjects and three models. The time, memory and file sizes below cover the same four primary inputs as the main benchmark, once each per variant. These runs used a fixed order of 1-step, MF and DMD for each input. Treat the small timing sample as a guide to the extra work of producing all three formats and the manifest.

| Variant | Median CLI | Peak footprint | Median PLY | Median SPZ | Median GLB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1-step | 7.58 s | 3.09 GiB | 135.4 MiB | 11.8 MiB | 49.5 MiB |
| 4-step MF | 9.21 s | 3.43 GiB | 131.6 MiB | 11.3 MiB | 49.4 MiB |
| 4-step DMD | 8.82 s | 3.90 GiB | 144.1 MiB | 11.9 MiB | 54.3 MiB |

All 18 PLYs matched their PLY-only counterparts byte for byte. We validated artifact hashes, GLB chunk and accessor lengths, index ranges, finite positions, bounds, vertex normals and triangle areas. Across 18,270,003 vertices and 36,558,433 triangles, we found no unreferenced vertices, zero-area faces or normals outside the 0.001 length tolerance. An independent two-sided CPU rasterizer projected each GLB at the same pose and distance as its splat. Mean GLB-to-PLY silhouette overlap was 99.2% across 153 held-out views at seed 42, using fixed cameras for the synthetic objects and input-fitted distances for the photographs.

Across the 12 primary outputs, SPZ used 9.1% of the total PLY storage. The two formats had 99.976% mean silhouette overlap and 3.03 mean absolute RGB difference on the 0–255 scale across 96 paired views. Both formats were rendered with all points.

The GLB uses the model's own voxel and mesh heads, marching tetrahedra and colors from nearby Gaussians. It can differ in topology and shading from [Apple's demo](https://github.com/apple-aiml-research/ml-flito), which also offers a separate fine-tuned occupancy checkpoint and FlexiCubes. Silhouette agreement does not certify a watertight or printable surface.

## Native reference checks

We compared Swift with [Apple's MLX implementation](https://github.com/apple-aiml-research/ml-flito/tree/8eb704e8fc34c09b86e939cfe105ced95a1cb78c) on the same prepared pixels, FP16 EMA tensors and seed-42 noise. The reference harness ran the upstream spatial DINO and transformer modules with Python MLX 0.32.4 and an independent Euler loop. All 84,418,560 conditioning values and 3,145,728 final latent values across four subjects × three checkpoints matched exactly on this setup. This checks the encoder and sampler. It does not cover foreground selection, LiTo decoding, surface extraction or rendering. Identical numeric seeds across MLX and PyTorch need not yield matching noise.

Separately, we ran [Apple’s FP32 MLX Gaussian decoder](https://github.com/apple-aiml-research/ml-flito/blob/8eb704e8fc34c09b86e939cfe105ced95a1cb78c/src/lito/mlx/models/gaussian_decoder.py) on the same native latent and occupied cell centers, with independently grouped attention windows. Across 7,151,936 splats in those 12 runs, the largest file-level relative L2 errors were 3.68e-05 for raw shape and 1.54e-05 for raw color. An independent conversion of the reference values to the exported coordinate frame gave a maximum absolute position difference of 0.00014 per axis in normalized object units. Small numerical differences remain in this stage. The experiment shares the native occupancy prediction and does not validate that prediction independently.

The real checkpoints exposed rounding differences in normalization and sampling, and a mismatch between the model's conditioning camera and the viewer. The tested runtime exports positions, ellipsoids and directional color in the same Y-up frame. The optional sparse mesh path evaluates one kernel row at a time and releases temporary buffers between rows.

## Reproduce a trial

Review the model license before installing. Supply an installed variant's managed ID and a fresh output directory for each trial. Run this from the repository root with a release build.

```sh
MLX_ENABLE_TF32=0 /usr/bin/time -l .build/release/mere.run vision image-to-3d-flito \
  docs/qualification/flito-native-20261219/inputs/robot.png \
  --model image-3d-flito-1step --seed 42 --format ply \
  --output ./robot-flito-1step-s42 --json
```

The other IDs are `image-3d-flito-4step-mfinit` and `image-3d-flito-4step-dmdinit`. See the [CLI guide](../../runtime/vision.md#flito-object-splats) for installation and export options.

- [Results and pinned checkpoint hashes](./results.json)
- [72 measured PLY trials](./timings.csv)
- [Quality by subject and seed](./quality-by-seed.csv)
- [12 measured combined exports](./mesh-timings.csv)
