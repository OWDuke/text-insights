# Claude Code task 06: Колеса, шини та посадка

## Input
- `manifest.csv` sources for `06_WHEELS_LIFT` plus prior accepted scenes
- `README.ua.md` and `QA_GATES.md`

## Execute autonomously
Model four wheels and separate tires, stock vs proposed +38mm visual ride height as scene variants. Do not assert tire fitment or suspension clearance based on image. Keep tires inside real fender profile pending size selection.

## Deliverables
- Independently editable Blender objects and reproducible Python scripts
- At least `FRONT`, `FRONT_3Q`, `SIDE`, `WIREFRAME` PNG previews at 1200px wide
- `evidence.md` mapping each geometry decision to source link or clearly marked estimate

## Gate
QA: wheelbase 2700mm; tires rotate and steer logically; compare both stock and lifted scenes; no tire-body intersection in neutral pose.

Do not mark ACCEPTED based on script success alone. Save `qa_06.json` as `PENDING_REVIEW` with preview links. Do not proceed automatically without explicit acceptance by reviewer/ChatGPT or user.
