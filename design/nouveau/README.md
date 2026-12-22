# Nouveau

Nouveau is the visual theme shared by [docs.mere.run](https://docs.mere.run/) and
[mere.run](https://mere.run/). This folder is the only place its colors, fonts,
and wordmark are defined.

| File | Purpose |
|---|---|
| `tokens.json` | Colors for light and dark, and the font families. Edit this file. |
| `build.mjs` | Writes `nouveau.css`. Also holds the wordmark and the page width. |
| `nouveau.css` | The generated stylesheet. Don't edit it. |
| `fonts/` | The font files, with their Open Font Licenses. |

## Change the theme

1. Edit `tokens.json`.
2. Run `node design/nouveau/build.mjs`.
3. Commit both files. `pnpm docs:build` fails if the stylesheet is out of date.
4. After the change reaches `main`, run `pnpm sync:nouveau` in `mere-run-site`.
   Its CI fails until the copy there matches `main`.

## Where it's used

- **Docs:** `docs/.vitepress/theme/mere/mere-theme.css` imports the stylesheet and
  maps it to VitePress. Dark mode follows the `.dark` class on the root element.
- **Site:** `mere-run-site/public/nouveau/` is a copy. The site is light only.

The macOS and iOS apps don't use these tokens yet. Their palette is in
[`DESIGN.md`](../../DESIGN.md).
