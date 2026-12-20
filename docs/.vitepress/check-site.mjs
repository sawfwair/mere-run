import { copyFile, mkdir, readFile, readdir, realpath } from 'node:fs/promises'
import { dirname, join, relative, sep } from 'node:path'

// VitePress checks Markdown page names before rendering. The generated site
// also has links from the theme, heading fragments and downloadable results.
const origin = 'https://docs.invalid'
const evidence = /^(architecture|benchmarks|qualification)\/(?:[\w-][\w.-]*\/)*[\w-][\w.-]*\.(json|xml)$/

function pagePath(file) {
  return file === 'index.html' || file.endsWith('/index.html')
    ? file.slice(0, -'index.html'.length)
    : file.slice(0, -'.html'.length)
}

export async function checkSite({ srcDir, outDir, site }) {
  const base = new URL(site.base, origin)
  const entries = await readdir(outDir, { recursive: true, withFileTypes: true })
  const files = new Set(entries.filter(entry => entry.isFile()).map(entry => {
    const path = join(entry.parentPath ?? entry.path, entry.name)
    return relative(outDir, path).split(sep).join('/')
  }))
  const pages = new Map()
  const errors = new Set()
  for (const file of files) {
    if (!file.endsWith('.html') || file === '404.html') continue
    // Read the quoted attributes that VitePress emits. Code samples are
    // escaped in the rendered HTML and must not count as links.
    const html = await readFile(join(outDir, file), 'utf8')
    const ids = new Set(Array.from(html.matchAll(/<[^<>]+?\sid="([^"]+)"/g), m => m[1]))
    const links = Array.from(
      html.matchAll(/<(?:a|img|source|link|script)\b[^<>]*?\s(?:href|src)="([^"]+)"/g),
      m => m[1]
    )
    pages.set(pagePath(file), { ids, links, destinations: new Set() })
  }

  const source = await realpath(srcDir)
  for (const [from, page] of pages) {
    const url = new URL(from, base)
    for (const link of page.links) {
      const target = new URL(link, url)
      if (target.origin !== origin) continue
      const error = '/' + from + ' → ' + link
      if (!target.pathname.startsWith(base.pathname)) {
        errors.add(error)
        continue
      }
      const path = decodeURIComponent(target.pathname.slice(base.pathname.length))
      const name = path.endsWith('.html') ? pagePath(path) : path
      const destination = pages.get(name)
      if (destination) {
        page.destinations.add(name)
        if (target.hash && !destination.ids.has(decodeURIComponent(target.hash.slice(1)))) errors.add(error)
        continue
      }
      if (files.has(path)) continue

      // Reports live next to their source data. Publish only linked evidence
      // in the report directories, preserving the original bytes and paths.
      if (evidence.test(path)) {
        const input = await realpath(join(source, path)).catch(() => null)
        if (input && relative(source, input).split(sep).join('/') === path) {
          const output = join(outDir, path)
          await mkdir(dirname(output), { recursive: true })
          await copyFile(input, output)
          files.add(path)
          continue
        }
      }
      errors.add(error)
    }
  }

  if (!pages.has('')) throw new Error('Missing documentation home page (index.html)')
  const reached = new Set([''])
  for (const path of reached) {
    for (const next of pages.get(path).destinations) reached.add(next)
  }
  for (const path of pages.keys()) {
    if (!reached.has(path)) errors.add('No link from the documentation home page to /' + path)
  }
  if (errors.size) throw new Error('Broken documentation links\n' + [...errors].sort().join('\n'))
}
