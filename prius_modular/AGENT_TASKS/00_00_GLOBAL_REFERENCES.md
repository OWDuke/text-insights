# Claude Code task 00: Габарити, система координат, зовнішні референси

## Input
- `manifest.csv` sources for `00_GLOBAL_REFERENCES` plus prior accepted scenes
- `README.ua.md` and `QA_GATES.md`

## Execute autonomously
Set coordinate frame: +X car forward, +Y car left, +Z up; 1 unit = 1 metre. Use 2017 US Prius dimensions 4.540 m length, 1.760 m width, 1.475 m stock height, 2.700 m wheelbase. Verify against factory brochure. Reference photographs are perspective, not orthographic. Save dimensions.json, cameras.blend, reference_board.png, sources.json.

## Deliverables
- Independently editable Blender objects and reproducible Python scripts
- At least `FRONT`, `FRONT_3Q`, `SIDE`, `WIREFRAME` PNG previews at 1200px wide
- `evidence.md` mapping each geometry decision to source link or clearly marked estimate

## Gate
QA: all dimensions documented, reference overlays tagged perspective, no invented mount points.

Do not mark ACCEPTED based on script success alone. Save `qa_00.json` as `PENDING_REVIEW` with preview links. Do not proceed automatically without explicit acceptance by reviewer/ChatGPT or user.
