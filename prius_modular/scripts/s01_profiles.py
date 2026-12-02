"""Stage 01 - extract body profiles from REAL photographs through the fitted cameras.
Plain Python 3 (numpy, opencv, pillow). Writes references/derived/side_profile_photo.json,
front_width_photo.json and 01_body_shell/renders/01_PROFILE_CHECK_side.png"""
import json, os
import numpy as np, cv2
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DER = os.path.join(ROOT, 'references', 'derived'); PH = os.path.join(ROOT, 'references', 'photos')
cams = {c['name']: c for c in json.load(open(os.path.join(ROOT, '00_global', 'cameras.json')))['cameras']}


def ray(c, u, v):
    R = np.array(c['R_world_to_cam']); C = np.array(c['cam_center_world'])
    d = R.T @ np.array([(u - c['cx']) / c['fx'], (v - c['cy']) / c['fy'], 1.0])
    return C, d / np.linalg.norm(d)


def hit_plane_y(c, u, v, y0):
    C, d = ray(c, u, v); t = (y0 - C[1]) / d[1]; return C + t * d


def project(c, P):
    R = np.array(c['R_world_to_cam']); t = np.array(c['t'])
    p = (R @ np.asarray(P, float).T).T + t
    return np.stack([c['fx'] * p[:, 0] / p[:, 2] + c['cx'], c['fy'] * p[:, 1] / p[:, 2] + c['cy']], 1)


def side_profile():
    c = cams['REAL_side_left_Dambrans_CC_BY_2']
    im = np.array(Image.open(os.path.join(PH, c['name'] + '.jpg')).convert('RGB'))
    hsv = cv2.cvtColor(im, cv2.COLOR_RGB2HSV).astype(int)
    Hh, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    sky = (S > 55) & (Hh > 85) & (Hh < 118)
    top = []
    for u in range(88, 1192, 2):
        v0 = 428 if u < 335 or u > 1120 else 150          # below horizon near nose/tail (cranes, trees)
        col = ~sky[v0:640, u]
        # require 3 consecutive non-sky pixels
        run = np.convolve(col.astype(int), np.ones(3, int), 'valid')
        k = np.argmax(run >= 3)
        if run[k] >= 3:
            top.append((u, int(v0 + k)))
    # bottom: scan upward from ground for bright body over dark shadow, between wheels / overhang bottoms
    bot = []
    car_white = (S < 50) & (V > 150)
    for u in list(range(100, 225, 3)) + list(range(372, 900, 3)) + list(range(1060, 1180, 3)):
        col = car_white[440:640, u]
        idx = np.where(col)[0]
        if len(idx):
            bot.append((u, int(440 + idx.max())))
    T = [dict(u=u, v=v, **dict(zip(("X", "Y", "Z"), map(float, hit_plane_y(c, u, v, 0.0).round(4))))) for u, v in top]
    B = [dict(u=u, v=v, **dict(zip(("X", "Y", "Z"), map(float, hit_plane_y(c, u, v, 0.80).round(4))))) for u, v in bot]
    json.dump(dict(note='side photo silhouette back-projected: top onto plane Y=0 (centre crown), bottom onto Y=0.80 '
                        '(near-side sill). PERSPECTIVE source; ESTIMATED planes.', top=T, bottom=B),
              open(os.path.join(DER, 'side_profile_photo.json'), 'w'), indent=0)
    # comparison image: photo top (red), blueprint top projected through camera (blue)
    bp = json.load(open(os.path.join(DER, 'blueprint_profile.json')))['rows']
    P = np.array([[r[0], 0.0, r[1]] for r in bp])
    uv = project(c, P)
    img = Image.fromarray(im); d = ImageDraw.Draw(img)
    d.line([tuple(p) for p in uv], fill=(0, 90, 255), width=2)
    for u, v in top:
        d.point((u, v), fill=(255, 0, 0))

    d.rectangle((0, 0, 1280, 30), fill=(0, 0, 0))
    d.text((8, 8), 'PERSPECTIVE side photo: red = photo silhouette (top, auto; invalid near nose/tail horizon), blue = getoutlines blueprint top projected via fitted camera',
           fill=(255, 255, 255))
    os.makedirs(os.path.join(ROOT, '01_body_shell', 'renders'), exist_ok=True)
    img.save(os.path.join(ROOT, '01_body_shell', 'renders', '01_PROFILE_CHECK_side.png'))
    # numeric comparison
    Xp = np.array([t['X'] for t in T]); Zp = np.array([t['Z'] for t in T])
    o = np.argsort(Xp); Xp, Zp = Xp[o], Zp[o]
    Xb = np.array([r[0] for r in bp]); Zb = np.array([r[1] for r in bp])
    U = np.array([t['u'] for t in T])[o]; Vv = np.array([t['v'] for t in T])[o]
    m = (Xp > Xb.min()) & (Xp < Xb.max()) & (U > 360) & (U < 1100) & (Vv < 420)   # reliable segmentation only
    dz = Zp[m] - np.interp(Xp[m], Xb, Zb)
    print('photo vs blueprint top (u 360..1100): mean %.1f mm, median|.| %.1f mm, 95%% |.| %.1f mm, n=%d' % (
        dz.mean() * 1000, np.median(np.abs(dz)) * 1000, np.percentile(np.abs(dz), 95) * 1000, m.sum()))
    json.dump(dict(mean_mm=float(dz.mean() * 1000), median_abs_mm=float(np.median(np.abs(dz)) * 1000),
                   p95_abs_mm=float(np.percentile(np.abs(dz), 95) * 1000), n=int(m.sum()),
                   region='roof/greenhouse/hood, photo u 360..1100'),
              open(os.path.join(DER, 'side_photo_vs_blueprint.json'), 'w'), indent=1)
    print('photo X range %.3f .. %.3f' % (Xp.min(), Xp.max()))
    return T, B


def front_width():
    """half-width vs height from the traced outer silhouette of the front photo (archived experiment trace),
    back-projected onto plane X = 0.0 (front axle; widest section of the front fenders, ESTIMATED)."""
    c = cams['REAL_front_Dambrans_CC_BY_2']
    real = [(230, 430), (275, 390), (350, 360), (390, 330), (406, 322), (425, 312), (455, 287),
            (480, 272), (500, 269), (550, 266), (600, 267), (650, 271), (700, 275), (710, 280)]
    out = []
    for v, u in real:
        C, d = ray(c, u, v)
        # depth plane: greenhouse rows (v<330) lie near the A-pillar (X ~ -1.0), body rows at the front axle
        X0 = -1.0 if v < 330 else 0.0
        t = (X0 - C[0]) / d[0]; P = C + t * d
        out.append(dict(u=u, v=v, X_plane=X0, half_width=float(abs(P[1])), Z=float(P[2])))
    json.dump(dict(note='front photo silhouette (hand-traced, archived) back-projected to X planes; ESTIMATED depths',
                   rows=out), open(os.path.join(DER, 'front_width_photo.json'), 'w'), indent=1)
    for r in out:
        print('  z=%.3f  half-width=%.3f' % (r['Z'], r['half_width']))


if __name__ == '__main__':
    side_profile(); front_width()


def blueprint_dlo():
    """Window (DLO) bottom/top per X from the blueprint's closed window regions."""
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from s00_measure import bp_x_to_X, bp_y_to_Z
    im = np.array(Image.open(os.path.join(PH, 'blueprint_side_getoutlines_CC_BY_4.png')).convert('L'))[:560]
    ink = (im < 140).astype(np.uint8)
    mask = np.zeros(ink.shape, bool)
    for x, y in ((850, 120), (560, 110), (410, 105), (1100, 170)):   # front door, rear door, quarter, front quarter glass
        ff = ink * 255; m = np.zeros((ink.shape[0] + 2, ink.shape[1] + 2), np.uint8)
        cv2.floodFill(ff, m, (x, y), 128); mask |= ff == 128
    mask = cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)   # close pillar gaps
    rows = []
    for x in range(300, 1200, 4):
        c = np.where(mask[:, x])[0]
        if len(c) > 8:
            rows.append((float(bp_x_to_X(x)), float(bp_y_to_Z(c.max())), float(bp_y_to_Z(c.min()))))
    rows.sort()
    json.dump(dict(note='blueprint window regions: X, z_bottom (belt), z_top (DLO top)', rows=rows),
              open(os.path.join(DER, 'blueprint_dlo.json'), 'w'), indent=0)
    print('DLO X range %.3f..%.3f' % (rows[0][0], rows[-1][0]))
    for r in rows[::15]:
        print('  X=%.3f belt=%.3f top=%.3f' % r)


if __name__ == '__main__':
    blueprint_dlo()
