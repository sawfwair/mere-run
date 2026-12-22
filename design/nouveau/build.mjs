// Write nouveau.css and Studio's NouveauTokens.swift from tokens.json. With --check, fail if either is out of date.
import { readFile, writeFile } from 'node:fs/promises'

const { color, font } = JSON.parse(await readFile(new URL('tokens.json', import.meta.url), 'utf8'))
const lines = (entries, line) => Object.entries(entries).map(line).join('\n')
const colors = appearance => lines(color, ([name, value]) => `  --${name}: ${value[appearance]};`)

const css = `/* Nouveau. Generated from tokens.json in mere-run/design/nouveau. Do not edit.
   Keep the three OFL files with the fonts. */
${lines(font, ([, { family, file, weight }]) => `@font-face {
  font-family: '${family}';
  src: url('./fonts/${file}') format('woff2');
  font-weight: ${weight};
  font-display: swap;
}`)}

:root {
${colors('light')}
${lines(font, ([name, { family, fallback }]) => `  --${name}: '${family}', ${fallback};`)}
  --accent-on-dark: ${color.accent.dark};
  --mono: ui-monospace, 'SFMono-Regular', Menlo, monospace;
  --measure: min(90%, 1344px);
}

.dark {
${colors('dark')}
}

.wordmark {
  display: inline-flex;
  font: 500 51px/.98 var(--mark);
  letter-spacing: -.05em;
  transform: rotate(-3deg) translateY(-3px);
  color: var(--ink);
}
.wordmark span {
  color: var(--accent);
}
`

const swiftName = name => name.replace(/-(.)/g, (_, letter) => letter.toUpperCase())
const swift = `// Nouveau. Generated from design/nouveau/tokens.json. Do not edit.

/// The colors and typefaces Studio shares with the docs and mere.run.
package enum Nouveau {
${lines(color, ([name, { light, dark }]) => `    package static let ${swiftName(name)} = (light: "${light.slice(1)}", dark: "${dark.slice(1)}")`)}

    package static let markFamily = "${font.mark.family}"
    package static let displayFamily = "${font.display.family}"
}
`

const outputs = { 'nouveau.css': css, '../../apps/macos/StudioUI/NouveauTokens.swift': swift }
for (const [path, text] of Object.entries(outputs)) {
  const output = new URL(path, import.meta.url)
  if (!process.argv.includes('--check')) await writeFile(output, text)
  else if (await readFile(output, 'utf8') !== text) {
    console.error(`${path} is out of date. Run: node design/nouveau/build.mjs`)
    process.exitCode = 1
  }
}
