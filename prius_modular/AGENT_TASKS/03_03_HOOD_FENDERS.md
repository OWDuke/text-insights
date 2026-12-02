# Claude Code task 03: Капот, крила і стики

## Input
- `manifest.csv` sources for `03_HOOD_FENDERS` plus prior accepted scenes
- `README.ua.md` and `QA_GATES.md`

## Execute autonomously
Create Hood, Fender_L, Fender_R independently. Align bonnet edge and fender-to-lamp contours. Use repair images to reason about adjacent panels, but no imaginary fixed tolerances. Output separate meshes.

## Deliverables
- Independently editable Blender objects and reproducible Python scripts
- At least `FRONT`, `FRONT_3Q`, `SIDE`, `WIREFRAME` PNG previews at 1200px wide
- `evidence.md` mapping each geometry decision to source link or clearly marked estimate

## Gate
QA: top edge of lamps, hood, fenders meet without huge intersections; visually compare 3/4 front and head-on.

Do not mark ACCEPTED based on script success alone. Save `qa_03.json` as `PENDING_REVIEW` with preview links. Do not proceed automatically without explicit acceptance by reviewer/ChatGPT or user.
