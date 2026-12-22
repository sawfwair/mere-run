<script setup lang="ts">
import { ref } from 'vue'
import { withBase } from 'vitepress'

const views = [
  {
    label: 'Still',
    model: 'FLUX 3 Klein',
    file: 'apex.webp',
    alt: 'A yellow coupe, a cactus, and a dark doorway against a pink wall.',
  },
  {
    label: 'Detections',
    model: 'Falcon Perception',
    file: 'detections.webp',
    alt: 'Falcon Perception marks the coupe, the cactus, and two different doors.',
  },
  {
    label: 'Depth',
    model: 'MoGe-2',
    file: 'depth.webp',
    alt: 'The pavement and coupe are bright in the depth estimate. The recessed entrance is dark.',
  },
]
const view = ref(views[0])
</script>

<template>
  <figure class="proof">
    <img
      :src="withBase('/annual/' + view.file)"
      :alt="view.alt"
      width="1280"
      height="720"
      fetchpriority="high"
    >
    <figcaption>
      <div role="group" aria-label="Compare the coupe images">
        <button
          v-for="item in views"
          :key="item.file"
          type="button"
          :aria-pressed="view.file === item.file"
          @click="view = item"
        >
          {{ item.label }}
        </button>
      </div>
      <span aria-live="polite">{{ view.model }}</span>
    </figcaption>
  </figure>
</template>

<style scoped>
.proof {
  width: 100%;
  margin: 0;
  color: var(--mere-ink-muted);
  font-size: 15px;
  letter-spacing: -.02em;
}
.proof img {
  display: block;
  width: 100%;
  aspect-ratio: 16 / 9;
  object-fit: contain;
  background: var(--mere-surface);
}
figcaption, [role="group"] {
  display: flex;
  align-items: center;
  gap: clamp(18px, 2vw, 32px);
}
figcaption {
  justify-content: space-between;
  border-bottom: 1px solid var(--mere-line);
}
button {
  position: relative;
  min-height: 56px;
  font: inherit;
  font-weight: 530;
  letter-spacing: inherit;
}
button:hover { color: var(--mere-ink); }
button[aria-pressed="true"] {
  color: var(--mere-accent);
  font-weight: 630;
}
button[aria-pressed="true"]::after {
  content: '';
  position: absolute;
  inset: auto 0 -1px;
  height: 2px;
  background: currentColor;
}
span { font: 12px/1.4 var(--vp-font-family-mono); }
@media (max-width: 540px) {
  figcaption { flex-wrap: wrap; gap: 0 16px; }
  button { min-height: 48px; }
  span { flex-basis: 100%; padding: 5px 0 10px; }
}
</style>
