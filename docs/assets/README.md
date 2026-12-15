# Assets of the documentation

## The map of the state of the project

`mappa_melampo.svg` (Italian, rendered with Graphviz from `mappa_melampo.dot`): every part of Melampo, what it
does, whether it is connected (green), built but not connected or off until it passes its criteria (yellow), never
started or waiting (grey), or a known limit (red); a thick blue border marks what changed in the last revision. It
is **one file, overwritten at every revision** (never a new file per date): edit the `.dot`, then
`dot -Tsvg docs/assets/mappa_melampo.dot -o docs/assets/mappa_melampo.svg`.

## The logo of Melampo AI

| File | Size | Where |
|---|---|---|
| `melampo-logo-on-light.png` | 819 × 437 px, transparent | the READMEs on a light background (dark text) |
| `melampo-logo-on-dark.png` | 819 × 437 px, transparent | the READMEs on a dark background (the original, light text) |
| `melampo-social-preview.png` | 1280 × 640 px, solid background | the repository's social preview (Settings → Social preview) |

The READMEs show the logo at 360 px wide, about twice the pixels on high-density screens; GitHub chooses the
version for the reader's theme (`<picture>` with `prefers-color-scheme`). GitHub recommends a social preview of at
least 640 × 320 px, 1280 × 640 for the best display, under 1 MB, and a solid background where transparency is not
supported. The original logo is the owner's (14 December 2026); the light-background version only darkens its text
(#2B3354).
