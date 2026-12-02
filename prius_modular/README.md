# Prius XW50 / ZVW51 — modular build (stages 00–01)

Status: **stages 00 and 01 PENDING_REVIEW. Work stopped here; no headlights, hood or bumper yet.**
Earlier procedural model: archived in `../archive/prius_zvw51_procedural_experiment/` (not used as geometry basis).

Pack documents: `README.ua.md`, `manifest.csv`, `QA_GATES.md`, `AGENT_TASKS/`.

| Stage | Main files | QA |
|---|---|---|
| 00 frame, dimensions, cameras | `00_global/` dimensions.json, sources.json, cameras.json, cameras.blend, reference_board.png, evidence.md, renders/ | `00_global/qa_00.json` |
| 01 body shell | `01_body_shell/` BodyShell.blend, shell_params.json, evidence.md, renders/ | `01_body_shell/qa_01.json` |

Frame: +X forward, +Y left, +Z up, metres; origin on the ground below the front-axle centre, stock height.

Rebuild (Blender 4.2 + Python 3 with numpy/opencv/pillow):
```
python3 scripts/s00_measure.py
blender -b -P scripts/s00_build_rig.py
python3 scripts/s01_profiles.py
python3 scripts/s01_fit_front.py <blender> 3      # optional re-fit
blender -b -P scripts/s01_build_shell.py -- --render
```
Photos in `references/photos/` are CC-licensed (authors/licences in `00_global/sources.json`); all are PERSPECTIVE, not orthographic.
