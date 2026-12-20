# Recreate the crossing

One yellow ferry, a lighthouse and two gulls. Start with the [showcase](https://mere.run/showcase/) still, find the objects in it, then estimate which are closest to the camera. You can run either part on its own.

<script setup>
import { withBase } from 'vitepress'
import MereRunProof from './.vitepress/theme/mere/components/MereRunProof.vue'
</script>

<MereRunProof />

<a :href="withBase('/crossing/crossing.webp')" download="crossing.webp">Download the original still (WebP, 202 KiB)</a>

## Set up

[Install the CLI](./getting-started.md) on an Apple silicon Mac. Save the image as
`crossing.webp` in your working directory. It was generated with
[FLUX 3 Klein](./runtime/image.md#flux-3-klein). You only need the saved image
to follow this guide.

Each section starts with the model it needs. Check your Mac's memory and
the estimated download size before pulling either model.

```bash
mere.run model capabilities --recommended
mere.run model pull vision-ground-falcon-perception --preflight --json
mere.run model pull vision-geometry-moge2-small --preflight --json
```

## Find objects

Falcon Perception takes a list of short descriptions and shows where each one
matches the picture. The [vision guide](./runtime/vision.md) recommends 24 GB
of unified memory for this model.

```bash
mere.run model pull vision-ground-falcon-perception
mere.run vision ground crossing.webp \
  --query "yellow boat" "lighthouse" "seagull" \
  --output detections.png --json-output detections.json \
  --mask-output-dir masks
```

Open `detections.png` and compare it with the original. In
<a :href="withBase('/crossing/detections.webp')">our run</a>, the three
queries found four objects. Falcon marked both gulls separately, along with
the boat and the lighthouse. Inspect `detections.json`
for coordinates and look in `masks/` for individual PNG masks. Each quoted
phrase is a separate query. Try changing `"seagull"` to `"bird"` and compare
the matches. Choose different output names to keep both runs.

## Estimate depth

MoGe-2 estimates the shape of the scene from a single view. The recommended
memory is 16 GB. Run it on the original still so the detection labels stay out
of the depth estimate.

```bash
mere.run model pull vision-geometry-moge2-small
mere.run vision geometry crossing.webp --output geometry
```

Open the `geometry` directory and compare the
<a :href="withBase('/crossing/depth.webp')">depth preview</a> with the surface
normals. Look along the roof of the boat and at the waterline. The point
cloud gives you another way to inspect the estimated distances. The scene
is fictional, so these measurements have no surveyed reference.

[Explore the rest of the crossing](https://mere.run/showcase/) or
[try another image](./runtime/vision.md).
