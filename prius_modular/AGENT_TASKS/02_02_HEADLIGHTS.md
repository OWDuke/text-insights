# Claude Code task 02: Окремі штатні фари

## Input
- `manifest.csv` sources for `02_HEADLIGHTS` plus prior accepted scenes
- `README.ua.md` and `QA_GATES.md`

## Execute autonomously
Create two independently transformable headlight meshes using detached lamp photos + installed views, with 2016–18 pre-facelift outlines. Avoid copying lamp geometry from user's AI render. Fit visually to BodyShell with provision for iteration. Output Headlight_L and Headlight_R.

## Deliverables
- Independently editable Blender objects and reproducible Python scripts
- At least `FRONT`, `FRONT_3Q`, `SIDE`, `WIREFRAME` PNG previews at 1200px wide
- `evidence.md` mapping each geometry decision to source link or clearly marked estimate

## Gate
QA: both lamps visually agree with pre-facelift real photos; no impossible mirrored markers; body gaps plausible visually.

Do not mark ACCEPTED based on script success alone. Save `qa_02.json` as `PENDING_REVIEW` with preview links. Do not proceed automatically without explicit acceptance by reviewer/ChatGPT or user.
