# Claude Code task 04: Змінний передній бампер

## Input
- `manifest.csv` sources for `04_FRONT_BUMPER` plus prior accepted scenes
- `README.ua.md` and `QA_GATES.md`

## Execute autonomously
Produce STOCK-STYLE bumper as an independent removable mesh: bumper shell, grille cutouts, lower grille, vertical DRL/trim zones when equipped. Use detached bumper photo, removal photos, parts diagrams, and real mounted image. Do NOT design a new custom bumper yet. Output Front_Bumper_BASE and no-bumper render.

## Deliverables
- Independently editable Blender objects and reproducible Python scripts
- At least `FRONT`, `FRONT_3Q`, `SIDE`, `WIREFRAME` PNG previews at 1200px wide
- `evidence.md` mapping each geometry decision to source link or clearly marked estimate

## Gate
QA: hide bumper -> body/lights remain intact. Contour aligns with lamps/fenders from 3 angles. No floating skin or unrealistic wave cuts.

Do not mark ACCEPTED based on script success alone. Save `qa_04.json` as `PENDING_REVIEW` with preview links. Do not proceed automatically without explicit acceptance by reviewer/ChatGPT or user.
