import assert from 'node:assert/strict'
import { access, mkdir, mkdtemp, readFile, rm, symlink, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { test } from 'node:test'
import { checkSite } from './check-site.mjs'

async function fixture(t, base = '/') {
  const root = await mkdtemp(join(tmpdir(), 'mere-docs-'))
  t.after(() => rm(root, { recursive: true, force: true }))
  const srcDir = join(root, 'src')
  const outDir = join(root, 'out')
  await mkdir(join(srcDir, 'qualification'), { recursive: true })
  await mkdir(join(outDir, 'api'), { recursive: true })

  const publish = (page, content) => writeFile(join(outDir, page), content)
  const home = (content = '') => publish('index.html',
    `<a class="VPLink" href="${base}api/guide#run">Run</a>${content}`)
  await home()
  await publish('api/guide.html', '<h1 id="run">Run</h1>')
  await publish('404.html', 'Page missing')
  const run = () => checkSite({ srcDir, outDir, site: { base } })
  return { srcDir, outDir, home, publish, run }
}

test('check clean URLs and explicit HTML paths under either base', async t => {
  for (const base of ['/', '/preview/']) {
    const { home, run } = await fixture(t, base)
    await home(`<a href="${base}api/guide.html#run">Run</a><a href="https://example.org/">External</a>`)
    await run()
  }
})

test('report missing fragments and unreachable pages together, ignoring code samples', async t => {
  const { home, publish, run } = await fixture(t)
  await publish('orphan.html', '<a href="/">Back</a>')
  await home('<a href="/api/guide#missing">Broken</a><code>&lt;a href="/orphan"&gt;</code>')
  await assert.rejects(run, error =>
    error.message.includes('/api/guide#missing') && error.message.includes('home page to /orphan'))
})

test('reject theme links that escape the preview base', async t => {
  const { home, run } = await fixture(t, '/preview/')
  await home('<a href="/api/guide">Outside the base</a>')
  await assert.rejects(run, /→ \/api\/guide/)
})

test('copy only linked reports and preserve their contents', async t => {
  const { home, srcDir, outDir, run } = await fixture(t)
  for (const file of ['a.json', 'b.xml', 'extra.json']) {
    await writeFile(join(srcDir, 'qualification', file), file + '\n')
  }
  await home('<a href="./qualification/a.json">JSON</a><a href="/qualification/b.xml">XML</a>')
  await run()
  for (const file of ['a.json', 'b.xml']) {
    assert.deepEqual(await readFile(join(outDir, 'qualification', file)),
      await readFile(join(srcDir, 'qualification', file)))
  }
  await assert.rejects(access(join(outDir, 'qualification/extra.json')), { code: 'ENOENT' })
})

test('reject missing assets, symlinks and files outside the report allowlist', async t => {
  const { home, srcDir, run } = await fixture(t)
  await writeFile(join(srcDir, 'data.json'), '{}')
  await symlink('../data.json', join(srcDir, 'qualification/link.json'))
  await writeFile(join(srcDir, 'qualification/notes.txt'), 'Notes')
  const paths = ['/data.json', '/qualification/link.json', '/qualification/notes.txt', '/missing.png']
  await home(paths.map(path => `<a href="${path}">File</a>`).join(''))
  await assert.rejects(run, error => paths.every(path => error.message.includes(path)))
})
