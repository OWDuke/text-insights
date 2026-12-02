# Claude Code task 07: Фінальна збірка, валідація і рендери

## Input
- `manifest.csv` sources for `07_ASSEMBLY_QA` plus prior accepted scenes
- `README.ua.md` and `QA_GATES.md`

## Execute autonomously
Assemble all independent parts, test hide/delete front bumper, create front/side/front-3q/rear-3q/wireframe/no-bumper renders. Collect source licensing and geometric confidence. Package blend, code, images and model metadata.

## Deliverables
- Independently editable Blender objects and reproducible Python scripts
- At least `FRONT`, `FRONT_3Q`, `SIDE`, `WIREFRAME` PNG previews at 1200px wide
- `evidence.md` mapping each geometry decision to source link or clearly marked estimate

## Gate
QA: no missing parts, independent front bumper, coherent scene at human scale; no unsupported 'ready for 3D printing' claim.

Do not mark ACCEPTED based on script success alone. Save `qa_07.json` as `PENDING_REVIEW` with preview links. Do not proceed automatically without explicit acceptance by reviewer/ChatGPT or user.
