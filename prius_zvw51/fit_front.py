"""Iteratively fits the front-end width so the model silhouette matches the hand-traced photo
silhouette (reference/ref_data.json:front_real_edge). Needs Blender + numpy/pillow.
    python3 fit_front.py <blender> [iterations]"""
import json, os, subprocess, sys
import numpy as np
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, 'reference')
blender = sys.argv[1]; iters = int(sys.argv[2]) if len(sys.argv) > 2 else 3
out = os.path.join(HERE, '_fit_tmp')
for it in range(iters + 1):
    subprocess.run([blender, '-b', '-P', os.path.join(HERE, 'generate_scene.py'), '--', '--out', out, '--overlay'],
                   check=True, capture_output=True)
    d = json.load(open(os.path.join(R, 'ref_data.json'))); cam = d['front_cam']
    a = np.array(Image.open(os.path.join(out, 'renders', 'overlay', 'front_raw.png')).convert('RGBA'))[..., 3] > 128
    real = np.array(d['front_real_edge'], float)
    cx = cam['cx']; rows = []
    for y in range(int(real[0, 0]), int(real[-1, 0]) + 1):
        if 312 <= y <= 388:
            continue                                  # mirror rows
        xs = np.where(a[y, :int(cx)])[0]
        if not len(xs):
            continue
        xr = np.interp(y, real[:, 0], real[:, 1])
        z = cam['hc'] - (y - cam['yc']) * (cam['D'] + 0.5) / cam['F']
        rows.append((z, (cx - xr) / (cx - xs.min()), xs.min() - xr))
    rows = np.array(rows)
    err = np.abs(rows[:, 2]); print(f'iter {it}: mean |dx| = {err.mean():.1f}px  max = {err.max():.1f}px', flush=True)
    if it == iters:
        break
    fit = json.load(open(os.path.join(R, 'front_fit.json')))
    zg = np.round(np.arange(0.15, 0.96, 0.05), 3)
    ratio = np.array([np.median(rows[np.abs(rows[:, 0] - z) < 0.04, 1]) if np.any(np.abs(rows[:, 0] - z) < 0.04) else 1.0 for z in zg])
    k_old = np.interp(zg, fit['z'], fit['k'])
    k_new = k_old * ratio
    json.dump({'z': zg.tolist(), 'k': np.round(k_new, 4).tolist()}, open(os.path.join(R, 'front_fit.json'), 'w'))
