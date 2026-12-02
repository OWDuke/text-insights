# Claude Code task 05: Двері, дзеркала і задня частина

## Input
- `manifest.csv` sources for `05_DOORS_MIRRORS_REAR` plus prior accepted scenes
- `README.ua.md` and `QA_GATES.md`

## Execute autonomously
Create simplified separate front/rear doors, windows, mirrors, door handles, tail lamps and rear bumper. Keep simpler detail than nose, but maintain proportional fit. Output independently selectable parts.

## Deliverables
- Independently editable Blender objects and reproducible Python scripts
- At least `FRONT`, `FRONT_3Q`, `SIDE`, `WIREFRAME` PNG previews at 1200px wide
- `evidence.md` mapping each geometry decision to source link or clearly marked estimate

## Gate
QA: doors and glass align with body; no obvious seams detached / displaced; mirrors have believable mounting.

Do not mark ACCEPTED based on script success alone. Save `qa_05.json` as `PENDING_REVIEW` with preview links. Do not proceed automatically without explicit acceptance by reviewer/ChatGPT or user.
