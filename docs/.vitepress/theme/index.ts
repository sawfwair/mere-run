import { createMereProductDocsTheme } from './mere/index.js'

export default createMereProductDocsTheme({
  productName: 'mere.run',
  productDomain: 'docs.mere.run',
  docsUrl: 'https://docs.mere.run/',
  productHref: 'https://mere.run',
  hero: 'run-proof',
  corePrefix: 'Run local models in Studio or the terminal.',
  guideHref: '/getting-started',
  architectureHref: '/architecture',
  operationsHref: '/development-workflow',
  workflowsHref: '/workflows',
  runtimeHref: '/runtime/image',
  pluginsHref: '/plugins',
  referenceHref: '/runtime/model-management',
  cliHref: '/cli',
  planes: [
    {
      name: 'Make something',
      signal: 'Generate images, video, music, speech, and 3D assets',
      href: '/runtime/image',
      accent: 'green',
      items: ['Images', 'Video', 'Audio'],
    },
    {
      name: 'Drive it from the CLI',
      signal: 'Find commands, inspect options, and read offline cookbooks',
      href: '/cli',
      accent: 'blue',
      items: ['Commands', 'Cookbooks', 'Setup'],
    },
    {
      name: 'Run a workflow',
      signal: 'Run a job locally, over SSH, or on a relay fleet',
      href: '/workflows',
      accent: 'plum',
      items: ['Graphs', 'Executors', 'Runs'],
    },
    {
      name: 'Add a plugin',
      signal: 'Typed graph providers that add nodes without entering the mere.run process',
      href: '/plugins',
      accent: 'copper',
      items: ['Catalog', 'Doctor', 'Providers'],
    },
  ]
})
