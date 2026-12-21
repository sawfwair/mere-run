# How many doors?

Look at the yellow coupe and the pink wall. Which door do you expect a model
to find when you ask for `door`?

Find objects with Falcon Perception or estimate their distance from the camera
with MoGe-2. Both tasks use [the coupe from study 03](https://mere.run/showcase/#detections). You can run either one on its own.

<script setup>
import { withBase } from 'vitepress'
import MereRunProof from './.vitepress/theme/mere/components/MereRunProof.vue'
</script>

<MereRunProof />

<a :href="withBase('/annual/apex.webp')" download="apex.webp">Download the original still (WebP, 191 KiB)</a>

## Set up

[Install the CLI](./getting-started.md) on an Apple Silicon Mac. Save the image
as `apex.webp` in your working directory. We made the still with [FLUX 3 Klein](./runtime/image.md#flux-3-klein).
You can use it without downloading FLUX.

Check your Mac’s memory and the size of each model before pulling it.

```bash
mere.run model capabilities --recommended
mere.run model pull vision-ground-falcon-perception --preflight --json
mere.run model pull vision-geometry-moge2-small --preflight --json
```

## Find objects

Falcon Perception takes short descriptions and locates matches in the image.
The [vision guide](./runtime/vision.md) recommends 24 GB of unified memory for
this model.

```bash
mere.run model pull vision-ground-falcon-perception
mere.run vision ground apex.webp \
  --query "yellow car" "cactus" "door" \
  --output detections.png --json-output detections.json \
  --mask-output-dir masks
```

To check your result, open `detections.png`. Click **Detections** in the
coupe preview to compare it with our run. Falcon returned four matches for
three queries.

| Query | Matches | Where to look |
| --- | ---: | --- |
| `yellow car` | 1 | The whole coupe, including its wheels |
| `cactus` | 1 | The tall plant beside the hood |
| `door` | 2 | The recessed entrance in the wall and the car door |

Check `detections.json` for the boxes. The coordinates are fractions of the
image width and height. The `masks` folder contains a PNG for each match.

Try `"doorway"` in place of `"door"`. Save the results under different names
and compare how the wording changes the matches.

## Estimate depth

Run MoGe-2 on the original still so the labels stay out of the estimate.
The recommended memory is 16 GB.

```bash
mere.run model pull vision-geometry-moge2-small
mere.run vision geometry apex.webp --output geometry
```

Open `geometry/apex-depth.png` or click **Depth** in the coupe preview.
MoGe-2 estimates that the pavement is closer to the camera than the car
roof, and the doorway is farther away. Lighter areas indicate shorter
distances in this preview.

Open `geometry/apex-normal.png` to see surface orientation. Look at how the
color changes where the pavement meets the wall. The point cloud in
`geometry/apex-points.ply` lets you inspect the result in a 3D viewer.
The model estimates these distances from one generated image.

## Try the interactive studies

You can try these in a browser. Open **How it was made** for commands, model sources, and the files to use on your Mac.

- [On the air](https://mere.run/showcase/#on-the-air) separates one recording into a voice and a backing track. Try muting each part.
- [After the ink dries](https://mere.run/showcase/#layers) turns a flat poster into four layers. Move the records and download the PSD.
- In [The next word](https://mere.run/showcase/#next-word), choose two words from Inkling’s suggestions. Compare two endings or download the draft to continue the story in Studio.
- [Make that Friday](https://mere.run/showcase/#friday) replays a spoken correction. Confirm or cancel the draft and see when the app can save a note.
- [Box office](https://mere.run/showcase/#box-office) removes three personal details from a fictional booking. Inspect the nodes that the second run reused.

[Follow the same booking through Graph Studio, a document plugin, Relay, and the local API](https://mere.run/workflow/).

## Try another subject

- [Explore a spiral staircase](https://mere.run/showcase/#geometry) and compare depth with surface normals.
- [Cut out a tin robot](https://mere.run/showcase/#image-to-3d) and reconstruct a textured mesh.
- [Read the type on a concert poster](https://mere.run/showcase/#ticket) with OCR.
