# Stage 01 — body shell: evidence

Status: **PENDING_REVIEW**. Visual body envelope only — not CAD, not accepted.

## Objects in BodyShell.blend
* `Shell_Cage` — master half cage (627 verts), live Mirror(Y) + Subdivision 2, creases on belt and sill. Edit this, re-run the script.
* `Shell_Front_Volume` (X > -0.40), `Shell_Cabin_Lower`, `Shell_Rear_Volume` (X < -2.30), `Shell_Roof`, `Shell_Glass`, `Shell_Wheel_Wells`
  — independent objects; arch openings are live Boolean modifiers (collection `01_Arch_Cutters`).
* `Placeholder_*` wheels — visual context only, not stage 06.
* Not modelled: doors, lamps, bumper detail, panel gaps, mount points.

## Decisions and sources
| Decision | Source / method | Status |
|---|---|---|
| Overall L/W/H/wheelbase | 00_global/dimensions.json (factory, indirect) | FACTORY |
| Centre-line top profile | getoutlines blueprint scaled to factory dims; checked vs real side photo via calibrated camera: blueprint-photo median 24 mm; final shell-photo median 4 px (~17 mm) | VERIFIED_VISUAL (side) |
| Sill / bottom line | blueprint silhouette, wheels removed, floor >= 0.13 m | ESTIMATED |
| Belt line, DLO top | blueprint window regions (quadratic fit for belt, running max for top) | ESTIMATED |
| Lower-body half-width | factory width 1.760 m held fixed; height profile from front photo | VERIFIED_VISUAL (front) |
| Nose plan rounding | fitted so the front-photo silhouette matches (mean 2.1 px, 404 rows; mirrors excluded) | VERIFIED_VISUAL (front) / plan depth ESTIMATED |
| Greenhouse width | front photo, single scale factor gh_k | VERIFIED_VISUAL (front), +-9 px near A-pillar |
| Plan shape cross-check | front-left 3/4 photo through a camera NOT fitted to the shell (6 landmarks, 8 px): silhouette agrees visually | VERIFIED_VISUAL (3/4, qualitative) |
| Hood crown / fender shoulder drop | hood_crown_table, judged from photos | ESTIMATED |
| Tail plan rounding, rear shape | no calibrated rear photo | UNKNOWN / ESTIMATED |
| Glass/roof/volume split X planes | blueprint landmarks; splits kept outside the wheel arches | ESTIMATED |
| Arch radii | blueprint ink beyond tyre | ESTIMATED |

## Known shortcomings (for the reviewer)
* Silhouettes match in three calibrated views, but the **surface has no Prius character lines**: no sharp hood-to-fascia edge,
  no V-nose, no headlamp recesses, no door sculpting. In 3/4 view the front reads as a generic smooth volume
  (see `renders/01_COMPARE_front3q_left.png`). These belong to stages 02–03; the reviewer may still prefer REVISE here.
* Front-photo fit worst rows: roof crown top (31 px) and lowest bumper row (19 px).
* Rear end not checked against a calibrated photo.
* Small serrated edges where liners meet arch cuts.
