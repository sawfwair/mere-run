import { defineConfig } from 'vitepress'
import { existsSync } from 'node:fs'
import { cp } from 'node:fs/promises'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { checkSite } from './check-site.mjs'
import { mereMarkdown } from './theme/mere/markdown'

function resolveBase(): string {
  const explicit = process.env.DOCS_BASE?.trim()
  if (explicit) {
    return explicit.startsWith('/') ? explicit : `/${explicit}`
  }

  if (existsSync(new URL('../public/CNAME', import.meta.url))) {
    return '/'
  }

  const repository = process.env.GITHUB_REPOSITORY?.split('/')[1]
  if (repository) {
    return repository.endsWith('.github.io') ? '/' : `/${repository}/`
  }

  return '/'
}

export default defineConfig({
  title: 'mere.run',
  description: 'Run AI models on your Mac with Studio or the mere.run CLI. Find setup instructions, model requirements, and examples.',
  base: resolveBase(),
  head: [
    ['meta', { property: 'og:site_name', content: 'mere.run Docs' }],
    ['meta', { property: 'og:image', content: 'https://mere.run/docs-cover.jpg' }],
    ['meta', { property: 'og:image:alt', content: 'A yellow coupe and a tall cactus from the hands-on vision tutorial.' }],
    ['meta', { name: 'twitter:card', content: 'summary_large_image' }]
  ],
  cleanUrls: true,
  lastUpdated: true,
  async buildEnd(config) {
    const rawAssets = [
      'benchmarks/receipts',
      'benchmarks/glimmer-1.5-m5-max-summary.json',
      'benchmarks/lightonocr3-2026-10-08',
      'qualification/flito-native-20261219',
      'qualification/unlimited-ocr-2-metal-20261030',
      'benchmarks/embeddinggemma2-coreml-tokenizer-2026-10-13.json'
    ]
    for (const asset of rawAssets) {
      await cp(
        join(config.srcDir, asset),
        join(config.outDir, asset),
        { recursive: true }
      )
    }
    await cp(
      fileURLToPath(new URL('../../design/nouveau/fonts', import.meta.url)),
      join(config.outDir, 'fonts'),
      { recursive: true, filter: path => !path.endsWith('.woff2') }
    )
    await checkSite(config)
  },
  srcExclude: [
    'README.md',
    'macos-studio-capability-review.md',
    'macos-studio-v2.md',
    'falcon-perception-disparity-report.md',
    'architecture/vfx-geometry-model-report.md',
    'benchmarks/vfx-geometry-apple-silicon.md'
  ],
  markdown: mereMarkdown(),
  themeConfig: {
    siteTitle: '<span class="visually-hidden">mere.run </span>Docs',
    search: {
      provider: 'local',
      options: {
        translations: {
          // Use the button text and the platform-specific shortcut as its name.
          button: { buttonAriaLabel: '' }
        }
      }
    },
    nav: [
      { text: 'Guides', items: [
        { text: 'Get started', link: '/getting-started' },
        { text: 'How many doors?', link: '/showcase' },
        { text: 'Generate images', link: '/runtime/image' },
        { text: 'Analyze images and video', link: '/runtime/vision' },
        { text: 'Automate a workflow', link: '/workflows' },
        { text: 'For business', link: '/business/' },
        { text: 'Serve a model', link: '/runtime/api-server' },
        { text: 'Graph Studio, Relay, and Plugins', link: 'https://mere.run/#ecosystem' }
      ] },
      { text: 'Models', link: '/runtime/model-management' },
      { text: 'CLI reference', link: '/cli' },
      { text: 'Capabilities', link: 'https://mere.run/capabilities/' },
      { text: 'Annual', link: 'https://mere.run/showcase/' }
    ],
    sidebar: [
      {
        text: 'Introduction',
        items: [
          { text: 'Docs home', link: '/' },
          { text: 'Getting started', link: '/getting-started' },
          { text: 'How many doors?', link: '/showcase' },
          { text: 'Troubleshoot on Mac', link: '/troubleshooting' },
          { text: 'macOS deep links', link: '/macos-deep-links' },
          { text: 'Linux quickstart', link: '/linux-quickstart' },
          { text: 'CLI reference', link: '/cli' },
          { text: 'Offline cookbooks', link: '/cookbooks' },
        ]
      },
      {
        text: 'For business',
        items: [
          { text: 'Business use cases', link: '/business/' },
          { text: 'Set up companion workflows', link: '/business/plugin-workflows' },
          { text: 'Collect research with traceable sources', link: '/business/cited-research' },
          { text: 'Review documents and extract fields', link: '/business/document-review' },
          { text: 'Prepare transcripts and timed captions', link: '/business/meeting-records' },
          { text: 'Retake shots and export timelines', link: '/business/editable-media' },
          { text: 'Prepare audio for an edit', link: '/business/audio-post' },
          { text: 'Hand off World captures and 3D assets', link: '/business/visual-handoffs' },
          { text: 'Review and export redacted images', link: '/business/approved-media' },
          { text: 'Train and evaluate a text adapter', link: '/business/local-text-adapters' },
          { text: 'Review pinned satellite observations', link: '/business/geospatial-review' },
          { text: 'Route tickets with GLiNER and Cua Driver', link: '/business/direct-ticket-triage' },
          { text: 'Triage tickets and save drafts', link: '/business/customer-support' },
          { text: 'Adapt an Ornith support workflow', link: '/business/adapt-support-workflow' },
          { text: 'Search your document archive', link: '/business/shared-archive' }
        ]
      },
      {
        text: 'Workflows and operations',
        items: [
          { text: 'Portable workflows', link: '/workflows' },
          { text: 'Graph Studio', link: '/graph/studio' },
          { text: 'Configuration', link: '/configuration' },
          { text: 'Quality gate', link: '/gate' },
          { text: 'Model sources', link: '/model-sources' },
          { text: 'Provider prompting guides', link: '/provider-prompting-guides' },
          { text: 'Companion plugins', link: '/plugins' },
          { text: 'Raycast example', link: '/raycast' }
        ]
      },
      {
        text: 'Benchmarks',
        items: [
          { text: 'Benchmarking overview', link: '/benchmarking' },
          { text: 'Fused model evaluation', link: '/benchmark-fused' },
          { text: 'Fused reference runs', link: '/benchmarks/fused-reference-runs' },
          { text: 'External evaluation packs', link: '/evaluation-packs' }
        ]
      },
      {
        text: 'Repository guides',
        items: [
          { text: 'Repository tour', link: '/repository-tour' },
          { text: 'Development workflow', link: '/development-workflow' },
          { text: 'Testing guide', link: '/testing' },
          { text: 'Documentation style', link: '/documentation-style' },
          { text: 'Documentation style audit', link: '/documentation-style-audit' },
          { text: 'Architecture reading map', link: '/architecture' },
          { text: 'mlx-swift fork policy', link: '/mlx-swift-fork' }
        ]
      },
      {
        text: 'Runtime families',
        items: [
          { text: 'Image runtime', link: '/runtime/image' },
          { text: 'Text runtime', link: '/runtime/text' },
          { text: 'Recursive Flint', link: '/runtime/flint' },
          { text: 'Inkling 2', link: '/runtime/inkling2' },
          { text: 'Nemotron 3.5 Bolt', link: '/runtime/nemotron-bolt' },
          { text: 'EmbeddingGemma 2', link: '/runtime/embeddinggemma2' },
          { text: 'PPLX Embed v2', link: '/runtime/pplx-embed-v2' },
          { text: 'Native Kolibri-1', link: '/runtime/kolibri' },
          { text: 'GLiNER2.5 classification', link: '/runtime/gliner25-decide' },
          { text: 'Clairic extraction', link: '/runtime/clairic' },
          { text: 'Laya decisions', link: '/runtime/laya' },
          { text: 'Clef decisions', link: '/runtime/clef' },
          { text: 'D1 decisions', link: '/runtime/d1' },
          { text: 'Nemotron Decision', link: '/runtime/nemotron-decision' },
          { text: 'Speech runtime', link: '/runtime/speech' },
          { text: 'Native Whistle', link: '/runtime/whistle' },
          { text: 'Native SOV-Transcribe-1', link: '/runtime/sov-transcribe' },
          { text: 'SOV-Omni-1-Mini', link: '/runtime/sov-omni' },
          { text: 'SOV-Omni speech evaluation', link: '/runtime/sov-omni-validation' },
          { text: 'Nemotron Transcribe', link: '/runtime/nemotron-transcribe' },
          { text: 'Vision runtime', link: '/runtime/vision' },
          { text: 'Unlimited-OCR-2', link: '/runtime/unlimited-ocr-2' },
          { text: 'Unlimited-SVG', link: '/runtime/unlimited-svg' },
          { text: 'Geospatial runtime', link: '/runtime/geo' },
          { text: 'Audio enhancement', link: '/runtime/audio' },
          { text: 'Music runtime', link: '/runtime/music' },
          { text: 'YuE2 qualification', link: '/runtime/yue2-qualification' },
          { text: 'ACE-Step validation', link: '/runtime/acestep-validation' },
          { text: 'SFX runtime', link: '/runtime/sfx' },
          { text: 'Video runtime', link: '/runtime/video' },
          { text: 'Persistent worlds', link: '/runtime/world' },
          { text: 'Model management', link: '/runtime/model-management' },
          { text: 'Local API server', link: '/runtime/api-server' },
          { text: 'Messages and Claude Code', link: '/runtime/messages-api' }
        ]
      },
      {
        text: 'Internals',
        items: [
          { text: 'CLI and runtime internals', link: '/internals/cli-and-runtime' },
          { text: 'Structured runs, preflights, and declarative actions', link: '/internals/structured-runs-preflight-actions' },
          { text: 'Source layout reference', link: '/internals/source-layout' },
          { text: 'Package responsibilities', link: '/internals/package-policy' },
          { text: 'Catalog and contract ownership', link: '/internals/catalog-contracts' },
          { text: 'Inference admission', link: '/internals/inference-admission' },
          { text: 'Runtime residency', link: '/internals/runtime-residency' },
          { text: 'Guarded acceleration audit', link: '/internals/guarded-acceleration' },
          { text: 'DiT forward-pass performance', link: '/internals/dit-performance' }
        ]
      },
      {
        text: 'Runtime boundaries',
        link: '/internals/cli-and-runtime#runtime-family-pattern',
        collapsed: true,
        items: [
          { text: 'Decode', link: '/internals/decode-runtime-boundaries' },
          { text: 'Gemma', link: '/internals/gemma-runtime-boundaries' },
          { text: 'Qwen', link: '/internals/qwen-runtime-boundaries' },
          { text: 'H3 and Laguna', link: '/internals/h3-laguna-runtime-boundaries' },
          { text: 'Image', link: '/internals/image-runtime-boundaries' },
          { text: 'LTX', link: '/internals/ltx-runtime-boundaries' },
          { text: 'Speech', link: '/internals/speech-runtime-boundaries' }
        ]
      },
      {
        text: 'Shared operations',
        link: '/internals/cli-and-runtime#top-level-flow',
        collapsed: true,
        items: [
          { text: 'Chat execution', link: '/internals/chat-execution' },
          { text: 'Image generation', link: '/internals/image-generation-operation' },
          { text: 'Single-image geometry', link: '/internals/geometry-generation-operation' },
          { text: 'Vision generation', link: '/internals/vision-generation-operations' },
          { text: 'Video generation', link: '/internals/video-generation-operation' },
          { text: 'Speech synthesis', link: '/internals/speech-synthesis-operation' },
          { text: 'Speech transcription', link: '/internals/speech-transcription-operation' },
          { text: 'Image training', link: '/internals/image-training-execution' },
          { text: 'Text training', link: '/internals/text-training-execution' },
          { text: 'Workflow execution', link: '/internals/workflow-execution' },
          { text: 'Studio prompt workspace', link: '/internals/studio-prompt-workspace' }
        ]
      }
    ],
    outline: {
      level: [2, 3]
    },
    docFooter: {
      prev: 'Previous',
      next: 'Next'
    },
    footer: {
      message: 'Released under the MIT License.',
      copyright: 'Copyright © 2026 Sawfwair Inc. and mere.run contributors'
    }
  }
})
