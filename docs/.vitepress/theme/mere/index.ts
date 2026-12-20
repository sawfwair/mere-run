/// <reference path="./vue-shim.d.ts" />

import DefaultTheme from 'vitepress/theme'
import type { Theme } from 'vitepress'
import MereLayout from './MereLayout.vue'
import {
  provideMereDocsThemeConfig,
  resolveMereProductDocsKeyColor,
  type MereAtlasPlane,
  type MereDocsKeyColorInput,
  type MereDocsThemeUserConfig,
} from './config.js'
import './mere-theme.css'

export * from './config.js'

export interface MereProductDocsThemeOptions {
  productName: string
  productDomain: string
  docsUrl: string
  productHref?: string
  hero?: MereDocsThemeUserConfig['hero']
  keyColor?: MereDocsKeyColorInput
  corePrefix?: string
  coreSuffix?: string
  guideHref?: string
  architectureHref?: string
  operationsHref?: string
  workflowsHref?: string
  runtimeHref?: string
  pluginsHref?: string
  referenceHref?: string
  cliHref?: string
  /** Override the generic four-plane atlas with product-specific copy. */
  planes?: MereAtlasPlane[]
}

export function createMereDocsTheme(config: MereDocsThemeUserConfig = {}): Theme {
  return {
    extends: DefaultTheme,
    Layout: MereLayout,
    enhanceApp(ctx) {
      DefaultTheme.enhanceApp?.(ctx)
      provideMereDocsThemeConfig(ctx.app, config)
    },
  }
}

export function createMereProductDocsTheme(options: MereProductDocsThemeOptions): Theme {
  const productHref = options.productHref ?? options.docsUrl
  const coreParts = options.productDomain.split('.')
  const corePrefix = options.corePrefix ?? coreParts.at(0) ?? 'mere'
  const coreSuffix = options.coreSuffix ?? (coreParts.slice(1).join('.') || 'docs')
  const guideHref = options.guideHref ?? '/'
  const architectureHref = options.architectureHref ?? guideHref
  const operationsHref = options.operationsHref ?? guideHref
  const workflowsHref = options.workflowsHref ?? guideHref
  const runtimeHref = options.runtimeHref ?? architectureHref
  const referenceHref = options.referenceHref ?? guideHref
  const pluginsHref = options.pluginsHref ?? referenceHref
  const cliHref = options.cliHref ?? referenceHref
  const planes: MereAtlasPlane[] = options.planes ?? [
    {
      name: `${options.productName} CLI`,
      signal: 'Complete command tree, setup paths, and practical cookbooks',
      href: referenceHref,
      accent: 'green',
      items: ['Commands', 'Cookbooks', 'Setup'],
    },
    {
      name: 'Portable workflows',
      signal: 'Immutable bundles across local, SSH, and relay executors',
      href: workflowsHref,
      accent: 'blue',
      items: ['Graphs', 'Executors', 'Runs'],
    },
    {
      name: 'Runtime families',
      signal: 'Image, text, audio, vision, video, 3D, and persistent worlds',
      href: runtimeHref,
      accent: 'plum',
      items: ['Multimodal', 'Resident', 'Local'],
    },
    {
      name: 'Companion plugins',
      signal: 'Verified external tools and typed graph providers',
      href: pluginsHref,
      accent: 'copper',
      items: ['Catalog', 'Doctor', 'Providers'],
    },
  ]

  return createMereDocsTheme({
    keyColor: resolveMereProductDocsKeyColor(options.productName, options.productDomain, options.keyColor),
    hero: options.hero ?? 'atlas',
    atlas: {
      eyebrowLeft: options.docsUrl.replace(/^https?:\/\//, '').replace(/\/$/, ''),
      eyebrowRight: 'docs online',
      corePrefix,
      coreSuffix,
      planes,
    },
    docsNetworkLabel: 'Resources',
    docsNetworkLinks: [
      { text: options.productName, href: productHref },
      { text: 'Model sources', href: '/model-sources' },
      { text: 'CLI reference', href: cliHref },
      { text: 'Troubleshooting', href: '/troubleshooting' },
    ],
    sectionSignals: [
      {
        match: ['/getting-started', '/business/', '/macos-deep-links', '/setup'],
        label: `${options.productName} guide`,
        detail: 'Install the CLI, choose a model, and run a task',
        primaryHref: '/',
        primaryText: 'Docs home',
        secondaryHref: referenceHref,
        secondaryText: 'Model guide',
      },
      {
        match: ['/architecture', '/internals/', '/repository-tour'],
        label: 'Architecture',
        detail: 'How the app, CLI, and model runtimes work together',
        primaryHref: architectureHref,
        primaryText: 'Architecture',
        secondaryHref: operationsHref,
        secondaryText: 'Development',
      },
      {
        match: ['/development-workflow', '/testing', '/benchmarking', '/qualification/', '/benchmarks/'],
        label: 'Development',
        detail: 'Build the project, run tests, and interpret measurements',
        primaryHref: operationsHref,
        primaryText: 'Build and test',
        secondaryHref: architectureHref,
        secondaryText: 'Architecture',
      },
      {
        match: ['/cli', '/configuration', '/model-sources', '/runtime/'],
        label: 'Reference',
        detail: 'Commands, models, and runtime settings',
        primaryHref: referenceHref,
        primaryText: 'Model guide',
        secondaryHref: cliHref,
        secondaryText: 'CLI reference',
      },
    ],
    defaultSectionSignal: {
      label: options.productName,
      detail: 'Guides and reference',
      primaryHref: '/',
      primaryText: 'Docs home',
      secondaryHref: guideHref,
      secondaryText: 'Get started',
    },
  })
}

export default createMereDocsTheme()
