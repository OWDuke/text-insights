# Stage 00 — evidence (dimensions, coordinate frame, references)

Status: **PENDING_REVIEW**. Nothing here is "accepted".

## Coordinate frame
| Decision | Value | Basis | Status |
|---|---|---|---|
| Axes | +X forward, +Y left, +Z up, 1 unit = 1 m | AGENT_TASKS/00 | SPECIFIED |
| Origin | ground plane, directly below front-axle centre, stock (unlifted) car | chosen so the front bumper and front axle stay near the origin | DECISION (documented) |

## Dimensions
| Quantity | Value (m) | Source | Status |
|---|---|---|---|
| Length | 4.540 | README.ua.md (Toyota 2017 US brochure). The brochure URL returned HTTP 403 (CloudFront block) to this environment and was **not re-read**; cross-check against published 2017 listings 178.7 in = 4539 mm | FACTORY (indirect) |
| Width w/o mirrors | 1.760 | same; listing 69.3 in = 1760 mm | FACTORY (indirect) |
| Height, stock | 1.475 | same; listing 58.1 in = 1476 mm | FACTORY (indirect) |
| Wheelbase | 2.700 | same; listing 106.3 in = 2700 mm | FACTORY (indirect) |
| Front / rear overhang | 0.9468 / 0.8932 | total 1.840 from spec, split by the side blueprint's pixel ratio (335.5 : 316.5 px) | ESTIMATED |
| Track F / R | 1.530 / 1.540 | front from a published listing (60.2 in); rear assumed | ESTIMATED |
| Ground clearance | 0.130 | listing 5.1 in | ESTIMATED |
| Stock tyre | 195/65R15, r = 0.317 (≈0.305 loaded) | typical Two/Three trim | ESTIMATED |
| Arch radii F / R | from blueprint, see dimensions.json | blueprint ink outside the tyre | ESTIMATED |

## References used
See `sources.json` (author, licence, URL for every local file and the full manifest).
* Same physical car (white, plate 880 BPR, K. Dambrāns, 2 Apr 2016, CC BY 2.0) photographed from front, left side,
  front-left 3/4 and front-right 3/4 → consistent multi-view evidence for stage 01.
* Additional: Mariordo front (CC BY-SA 4.0), Negawa JDM front (CC BY-SA 4.0), Hildebrand rear 3/4 (CC BY-SA 4.0).
* Side schematic: getoutlines.com 2016 Prius (CC BY 4.0) — a drawing, not factory data.
* **All photographs are PERSPECTIVE, not orthographic.** Overlays use fitted pinhole cameras.

## Photo cameras (`cameras.json`)
| Photo | Method | Result |
|---|---|---|
| REAL_side_left_Dambrans | OpenCV PnP, focal searched, 5 landmarks (2 wheel centres, bumper tip, tail tip, roof peak — the last three are ESTIMATED 3D positions) | f ≈ 3080 px, camera ≈ 12.8 m from car, mean reprojection 2.1 px |
| REAL_front_Dambrans | fitted in the archived experiment from 4 height landmarks + fender width; level, centred | F = 2476 px, 4.99 m ahead of the bumper |

Overlay checks: `renders/00_OVERLAY_*` (factory dimension box + stock wheel references seen through the fitted cameras).
These verify the frame/scale only; they do not verify any body shape.

## Not done / out of scope
* No mounting points, no hard points — none invented.
* Brochure not re-read (blocked), see above.
