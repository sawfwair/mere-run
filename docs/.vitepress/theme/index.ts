import { createMereProductDocsTheme } from './mere/index.js'

export default createMereProductDocsTheme({
  productName: 'mere.run',
  productDomain: 'docs.mere.run',
  docsUrl: 'https://docs.mere.run/',
  productHref: 'https://mere.run/',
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
      name: 'Make an image',
      signal: 'Generate an image from a prompt or edit a photo',
      href: '/runtime/image',
      accent: 'green',
      items: ['Prompts', 'Editing', 'Layers'],
    },
    {
      name: 'Find a CLI command',
      signal: 'Check the options for your installed CLI',
      href: '/cli',
      accent: 'blue',
      items: ['Commands', 'Cookbooks', 'Setup'],
    },
    {
      name: 'Run a workflow',
      signal: 'Run a job on this Mac, over SSH, or through Relay',
      href: '/workflows',
      accent: 'plum',
      items: ['Graphs', 'Executors', 'Runs'],
    },
    {
      name: 'Add a plugin',
      signal: 'Check a plugin’s requirements before you install it',
      href: '/plugins',
      accent: 'copper',
      items: ['Catalog', 'Doctor', 'Providers'],
    },
  ]
})
