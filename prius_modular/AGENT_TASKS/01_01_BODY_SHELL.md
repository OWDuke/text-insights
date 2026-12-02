# Claude Code task 01: Загальний кузов без деталізації

## Input
- `manifest.csv` sources for `01_BODY_SHELL` plus prior accepted scenes
- `README.ua.md` and `QA_GATES.md`

## Execute autonomously
Build low/mid-poly clean body envelope: roof, cabin glass, wheel wells, front/rear volumes. Do not model doors, bumpers, lights as welded geometry. Use front/side/3/4 evidence. Maintain symmetry where appropriate. Output BodyShell.blend and four renders.

## Deliverables
- Independently editable Blender objects and reproducible Python scripts
- At least `FRONT`, `FRONT_3Q`, `SIDE`, `WIREFRAME` PNG previews at 1200px wide
- `evidence.md` mapping each geometry decision to source link or clearly marked estimate

## Gate
QA: body recognizably 2016–18 Prius; compare real frontal and angled photographs; no visibly floating surfaces.

Do not mark ACCEPTED based on script success alone. Save `qa_01.json` as `PENDING_REVIEW` with preview links. Do not proceed automatically without explicit acceptance by reviewer/ChatGPT or user.
