# The SPYRES design

This page locks the visual design of **SPYRES** ("Stellar Physics in pYthon and
Rust for Evolution Simulations", lowercase `spyres` in code and packages). Every
number here is defined once in
[`scripts/docs/brand.py`](https://github.com/joshspeagle/SPYRES/blob/main/scripts/docs/brand.py),
which renders the marks, lockups, CSS tokens, matplotlib style, and the tables
below. Run `python scripts/docs/brand.py --check` to detect drift across assets,
tables, WCAG contrast ratios, and self-hosted fonts without modifying files or
needing local MESA reference logs.

## Concept

`spyres` evolves stars. The visual language draws that one idea: a star is a
set of nested shells around a burning core, and its evolution is a sequence of
timesteps. Shells are drawn as rings, timesteps as beads, and temperature uses
one colour scale from hot blue to cool red.

Beads are placed as on a Hertzsprung-Russell diagram, with luminosity
increasing upward and surface temperature decreasing to the right. Hot, bright
stars sit at the upper left, cool giants at the upper right, and faint white
dwarfs at the lower left.

## The mark

The mark represents a star and its life on a Hertzsprung-Russell diagram. The
star is cut open to show an envelope, burning shells, and a hot core, and it
stands for a main-sequence star at the turnoff. The giant branch leaves it from
below its right shoulder and climbs to the upper right, so each bead is brighter
and cooler than the one before. The beads are sampled from MESA `26.4.1` case
`star/1M_pre_ms_to_wd`, coloured by `log_Teff`, and sized by radius. At the
lower left, white-dwarf beads from the same run step down and to the right as
the remnant cools and fades, so they start blue and hot and end fainter and
cooler.

Three optical cuts simplify the shells and bead count as the icon shrinks:

<!-- cuts:start -->
| Cut | Used at | Shells | Giant beads | WD beads | Files |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `full` | 48 px and up | 4 | 6 | 5 | `mark-full-{light,dark}.svg` |
| `mid` | 24 to 47 px | 3 | 4 | 3 | `mark-mid-{light,dark}.svg` |
| `tiny` | below 24 px | 2 | 3 | 0 | `mark-tiny-{light,dark}.svg` |
<!-- cuts:end -->

The rounded app tile exports (`mark-tile-light.svg`, `mark-tile-dark.svg`) and
`favicon.svg` set the `tiny` cut on a dark rounded square so the warm star and
giant beads hold crisp contrast in small browser tabs.

Rules for the mark:

- Shells stay nested hot inside cool; never reorder rings or outline the star.
- Bead colours come from the run temperatures via `teff`; never recolour them
  by hand.
- Keep clear space around the mark equal to at least one quarter of its height.

## The wordmark

`spyres` is set in Fraunces ExtraBold (`800`), lower case, saved as SVG outlines
so every lockup renders identically before web fonts load. Each letter takes a
flat colour stepping from cool ink to warm amber as the word reads left to
right. The bowl of `p` is the shell star.

The `y` is a Hertzsprung-Russell diagram drawn in beads, mirrored from the
usual letter so its long stroke runs from the upper left to the lower right.
That long stroke is the zero-age main sequence, with one bead for each of
eleven stored MESA `26.4.1` reference runs. It starts at the top left with a
`20 Msun` star, hot, bright and blue, and ends at the tip of the tail with a
`0.085 Msun` star, cool, faint and red. Each bead takes the first history row of
its run where nuclear burning supplies the surface luminosity to within one
percent. The `0.085 Msun` run stops just short of that, at its own zero-age
limit, so it contributes its last row. `scripts/docs/brand.py` records the case,
the model number, and a hash prefix of the history file for every bead. The
junction is the `1 Msun` bead, the turnoff of `star/1M_pre_ms_to_wd`, and the
short arm is that run's giant branch rising from the junction to the upper
right. Bead colours follow `log_Teff` through `teff` and bead sizes follow
radius, on the same scale for both strokes.

Optical kerning pulls `p -> y` in by `20` font units (UPM `2000`) and leaves
`y -> r` unkerned. The top main-sequence bead stays clear of the bowl of `p`,
and the larger giant beads come close to the serif of `r` without touching it.
Two
lockups pair the mark with the wordmark: `lockup-{light,dark}.svg` (`mid` cut
for navigation bars) and `lockup-large-{light,dark}.svg` (`full` cut for headers
at 48 px and above).

## Colour

One brand hue, ember (`brand`), identifies `spyres` itself. Dark ink (`ink`)
represents the MESA reference. Both light (`#FAF8F5`) and dark (`#13141F`)
themes are designed independently rather than inverted. Plots stay on the light
figure ground (`#FAF8F5`) in both themes via `--s-figure-ground` so exported
diagnostic figures never need dual-theme PNGs.

WCAG 2.x contrast ratios are checked against the `Read against` column: text,
links, and note accents require `>= 4.5` (AA), graphical mark accents (`core`,
`cool`) require `>= 3.0`, and `rule` is reserved for decorative hairlines.

<!-- tokens:start -->
| Token | Role | Light | Contrast | Dark | Contrast | Read against |
| :--- | :--- | :--- | ---: | :--- | ---: | :--- |
| `bg` | page | `#FAF8F5` | 16.0 | `#13141F` | 15.4 | `ink` |
| `surface` | panels, code | `#F3EFE9` | 14.8 | `#1C1D2C` | 14.0 | `ink` |
| `raised` | hover, selected | `#EAE4DB` | 13.4 | `#262739` | 12.3 | `ink` |
| `rule` | hairlines, mesh (decorative) | `#E4DDD3` | 1.3 | `#2E3044` | 1.4 | `bg` |
| `ink` | text; the MESA reference in plots | `#1A1B2E` | 16.0 | `#ECEAF2` | 15.4 | `bg` |
| `ink-2` | secondary text, axes | `#5A5C72` | 6.2 | `#A3A5BD` | 7.6 | `bg` |
| `brand` | spyres itself: its runs, the mark's envelope | `#A24A0C` | 5.6 | `#FF9A5C` | 8.7 | `bg` |
| `link` | links, focus | `#8A3A0A` | 7.4 | `#FFB27A` | 10.4 | `bg` |
| `core` | hot cores, highlights (marks only) | `#C9651D` | 3.7 | `#FFC46B` | 11.6 | `bg` |
| `cool` | hot stars, remnants (marks only) | `#3A5BA0` | 6.2 | `#A9BEFF` | 10.0 | `bg` |
| `bar` | top bar and footer, both themes | `#13141F` | 15.4 | `#0D0E17` | 16.1 | `bar-text` |
| `bar-text` | text on the bar | `#ECEAF2` | 15.4 | `#ECEAF2` | 16.1 | `bar` |
| `tip` | "In plain words" notes | `#0E7C86` | 4.7 | `#3FB6C0` | 7.5 | `bg` |
| `warn` | warnings | `#9A6200` | 4.8 | `#E8AE52` | 9.2 | `bg` |
| `danger` | errors, divergences | `#B42318` | 6.2 | `#F97066` | 6.6 | `bg` |
<!-- tokens:end -->

Data ramps follow three fixed roles:

<!-- ramps:start -->
| Ramp | Role | Light stops | Dark stops |
| :--- | :--- | :--- | :--- |
| `teff-0..4` | surface temperature only, hot to cool | `#3A5BA0` `#7A86B8` `#C9651D` `#B0391F` `#8E2A1F` | `#A9BEFF` `#F3EEFF` `#FFC46B` `#FF9A5C` `#FF7A45` |
| `cat-0..4` | categories, in this order | `#A24A0C` `#3A5BA0` `#0E7C86` `#8F2E74` `#5E8A1C` | `#FF9A5C` `#A9BEFF` `#3FB6C0` `#D98CC4` `#9CC46A` |
| `seq-0..4` | sequential (abundance, depth) | `#F6E6D6` `#EFC39A` `#D9894E` `#A24A0C` `#5E2A10` | `#3A2418` `#6E3A1C` `#B55E28` `#F29A5A` `#FFD3A8` |
<!-- ramps:end -->

## Type

Fraunces carries display titles and wordmarks; Atkinson Hyperlegible Next and
Atkinson Hyperlegible Mono carry running prose, tables, and numerical columns so
ambiguous characters (`I l 1`, `O 0`) stay distinct. All font subsets (`latin`,
`latin-ext`) and licences live locally under `docs/assets/brand/fonts/` with no
third-party font CDN requests at runtime.

<!-- type:start -->
| Role | Face | Weight | Size | Line height |
| :--- | :--- | ---: | :--- | :--- |
| wordmark, home hero | Fraunces | 800 | outlines | 1.0 |
| page titles | Fraunces | 600 | 34 px | 1.15 |
| section headings | Fraunces | 600 | 22 px | 1.25 |
| subsection headings | Atkinson Hyperlegible Next | 600 | 17 px | 1.3 |
| running text | Atkinson Hyperlegible Next | 400 | 16.5 px | 1.6 |
| code, numbers in tables | Atkinson Hyperlegible Mono | 400 | 14 px | 1.5 |
| captions | Atkinson Hyperlegible Next | 400 | 14 px | 1.45 |
| labels (upper case) | Atkinson Hyperlegible Next | 600 | 12 px | 1.4 |
<!-- type:end -->

## Sizes

<!-- sizes:start -->
| Size | Value | Use |
| :--- | :--- | :--- |
| `accent-rule` | 3 px | rules marking the current page, notes, explainers |
| `focus` | 2 px | keyboard focus ring |
| `radius` | 3 px | maximum corner radius on controls, panels, and code |
| `figure-text` | 12 px | minimum figure label size at 390 px viewport width |
| `figure-max` | 36 rem | maximum width of plot panels in prose columns |
<!-- sizes:end -->

## Drawing rules

1. **One colour scale for temperature.** Surface and core temperatures use
   `teff`, hot blue to cool red. Other quantities use `seq` or `cat`.
2. **MESA is ink, spyres is brand.** Reference MESA `26.4.1` curves use `ink`
   dashed lines and `spyres` curves use `brand`. First-step divergences are
   marked in `danger`.
3. **Timesteps are beads.** Per-step diagnostics are drawn as discrete points,
   sized only when point size encodes a physical radius.
4. **Shells are rings, the mesh is hairlines.** Radial structure uses nested
   rings or mass-coordinate bands; zone edges use `rule` hairlines.
5. **Flat geometry.** No drop shadows, glows, or decorative gradients; keep
   corners at most `radius` (`3 px` on controls, panels, and code).
6. **Cite provenance.** Every figure names its MESA case and stage (or states
   `schematic`), uses words before colour, avoids colour-only cues, and keeps
   text at least `12 px` at a `390 px` mobile width.

## Components and accessibility

Top navigation and footers use `bar` in both themes, active sidebar links mark
the left edge with a `3 px` `brand` rule, concept explainers use at most one
`"In plain words"` callout in `tip`, and all interactive elements show a `2 px`
`link` focus ring while respecting `prefers-reduced-motion`. All pages target
WCAG 2.2 AA contrast at `390 px` and `1440 px` viewports.
