# Nouveau

Nouveau is the visual theme shared by [docs.mere.run](https://docs.mere.run/),
[mere.run](https://mere.run/), and the macOS Studio. This folder is the only
place its colors, fonts, and wordmark are defined.

| File | Purpose |
|---|---|
| `tokens.json` | Colors for light and dark, and the font families. Edit this file. |
| `build.mjs` | Writes `nouveau.css` and Studio's `NouveauTokens.swift`. Also holds the web wordmark and the page width. |
| `nouveau.css` | The generated stylesheet. Don't edit it. |
| `fonts/` | The font files, with their Open Font Licenses. |

## Change the theme

1. Edit `tokens.json`.
2. Run `node design/nouveau/build.mjs`.
3. Commit all three files. `pnpm docs:build` fails if a generated file is out of
   date, and a Studio test compares the app's colors with `tokens.json`.
4. After the change reaches `main`, run `pnpm sync:nouveau` in `mere-run-site`.
   Its CI fails until the copy there matches `main`.

## Where it's used

- **Docs:** `docs/.vitepress/theme/mere/mere-theme.css` imports the stylesheet and
  maps it to VitePress. Dark mode follows the `.dark` class on the root element.
- **Site:** `mere-run-site/public/nouveau/` is a copy. The site is light only.

- **macOS Studio:** `apps/macos/StudioUI/MereRunTheme.swift` maps
  `NouveauTokens.swift` to the app's roles, listed in [`DESIGN.md`](../../DESIGN.md).
  Its Instrument Serif is `fonts/display.woff2` saved as TrueType with fontTools.
  If you replace that font, convert it again.

The iOS app doesn't use these tokens yet.
