"""Fit shell widths to the REAL front photo silhouette (hand-traced outer edge, perspective camera).
    python3 scripts/s01_fit_front.py <blender> [iterations]
Adjusts shell_params.json: w_fit (lower body, per height) and gh_k (greenhouse)."""
import json, os, subprocess, sys
import numpy as np
from PIL import Image
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 3
PP = os.path.join(ROOT, '01_body_shell', 'shell_params.json')
cam = [c for c in json.load(open(os.path.join(ROOT, '00_global', 'cameras.json')))['cameras'] if c['name'] == 'REAL_front_Dambrans_CC_BY_2'][0]
REAL = np.array([(230, 430), (275, 390), (350, 360), (390, 330), (406, 322), (425, 312), (455, 287),
                 (480, 272), (500, 269), (550, 266), (600, 267), (650, 271), (700, 275), (710, 280)], float)
log = []
for it in range(N + 1):
    subprocess.run([B, '-b', '-P', os.path.join(ROOT, 'scripts', 's01_build_shell.py'), '--', '--fitcam'], check=True, capture_output=True)
    a = np.array(Image.open(os.path.join(ROOT, '01_body_shell', 'renders', 'fit', 'raw_REAL_front_Dambrans_CC_BY_2.png')).convert('RGBA'))[..., 3] > 128
    cx = cam['cx']; rows = []
    for v in range(int(REAL[0, 0]), int(REAL[-1, 0]) + 1):
        if 312 <= v <= 388:
            continue                                  # mirrors (not part of stage 01)
        xs = np.where(a[v, :int(cx)])[0]
        if not len(xs):
            continue
        xr = np.interp(v, REAL[:, 0], REAL[:, 1]); xm = xs.min()
        z = cam['cam_center_world'][2] - (v - cam['cy']) * cam['cam_center_world'][0] / cam['fx']   # plane X=0
        rows.append((v, z, (cx - xr) / (cx - xm), xm - xr))
    rows = np.array(rows); err = np.abs(rows[:, 3])
    msg = 'iter %d: mean |dx| %.1f px, max %.1f px (n=%d rows)' % (it, err.mean(), err.max(), len(rows)); print(msg, flush=True); log.append(msg)
    if it == N:
        break
    P = json.load(open(PP))
    low = rows[rows[:, 0] > 388]; gh = rows[rows[:, 0] < 312]
    zg = np.round(np.arange(0.15, 0.96, 0.05), 3)
    ratio = np.array([np.median(low[np.abs(low[:, 1] - z) < 0.05, 2]) if np.any(np.abs(low[:, 1] - z) < 0.05) else 1.0 for z in zg])
    # z <= 0.65: body width is fixed by the factory width (1.760 m); a too-wide projection means the nose is too
    # full in PLAN -> lengthen the plan rounding nose_A. z > 0.65 (fender shoulder / A-pillar base): scale width.
    nA = np.array(P['nose_A']); A_old = np.interp(zg, nA[:, 0], nA[:, 1])
    A_new = np.where(zg <= 0.65, np.clip(A_old / np.clip(ratio, 0.5, 1.5) ** 4, 0.30, 1.40), A_old)
    P['nose_A'] = [[float(z), round(float(a), 4)] for z, a in zip(zg, A_new)]
    k_old = np.interp(zg, P['w_fit']['z'], P['w_fit']['k'])
    k_new = np.where(zg > 0.65, k_old * ratio, 1.0)
    P['w_fit'] = {'z': zg.tolist(), 'k': np.round(k_new, 4).tolist()}
    if len(gh):
        P['gh_k'] = round(P.get('gh_k', 1.0) * float(np.median(gh[:, 2])), 4)
    json.dump(P, open(PP, 'w'), indent=1)
json.dump(dict(log=log), open(os.path.join(ROOT, '01_body_shell', 'fit_front_log.json'), 'w'), indent=1)
