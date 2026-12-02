"""
Builds reference data for generate_scene.py from:
  reference/side_blueprint.png  (getoutlines.com, "2016 Toyota Prius", CC BY 4.0) - right side view
  reference/front_photo.jpg     (Wikimedia Commons "Toyota Prius 2016 fv.jpg") - near-frontal photo
Outputs reference/ref_data.json + reference/side_labels.png + reference/front_labels.png
Run with a normal Python 3 (numpy, opencv-python, scipy, pillow).
"""
import json, os, sys
import numpy as np, cv2
from PIL import Image
from scipy import ndimage
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, 'reference')
S = 2.86e-3            # m per blueprint pixel (from wheelbase 941 px ~ 2.70 m and length)
X_TIP, Y_GND = 1601, 526
WHEEL_F, WHEEL_R = (1265.5, 414.5), (324.5, 414.5)


def bp2Lz(x, y):
    return (X_TIP - x) * S, (Y_GND - y) * S


def side():
    im = np.array(Image.open(os.path.join(R, 'side_blueprint.png')).convert('L'))[:560]
    ink = (im < 140).astype(np.uint8)
    k = cv2.dilate(ink, np.ones((3, 3), np.uint8), 1)
    ff = k * 255; m = np.zeros((ff.shape[0] + 2, ff.shape[1] + 2), np.uint8)
    cv2.floodFill(ff, m, (0, 0), 128); sil = ff != 128
    xs = np.arange(sil.shape[1]); top = np.full(len(xs), np.nan); bot = np.full(len(xs), np.nan)
    for x in xs:
        c = np.where(sil[:, x])[0]
        if len(c):
            top[x] = c.min(); bot[x] = c.max()
    # body bottom: ignore wheel columns, interpolate
    for cx, _ in (WHEEL_F, WHEEL_R):
        bot[int(cx - 150):int(cx + 150)] = np.nan
    good = ~np.isnan(bot)
    bot = np.interp(xs, xs[good], bot[good])
    prof = []
    for x in range(8, 1602, 3):
        L, zt = bp2Lz(x, top[x]); _, zb = bp2Lz(x, bot[x])
        prof.append([round(L, 4), round(zt, 4), round(zb, 4)])
    prof.sort()
    # wheel arch radius: first ink beyond tyre along upper half rays
    arches = []
    for cx, cy in (WHEEL_F, WHEEL_R):
        rs = []
        for a in np.linspace(np.radians(20), np.radians(160), 40):
            for r in range(122, 200):
                x, y = int(cx + r * np.cos(a)), int(cy - r * np.sin(a))
                if ink[y, x]:
                    rs.append(r); break
        arches.append(dict(L=bp2Lz(cx, cy)[0], zc=bp2Lz(cx, cy)[1], r=float(np.median(rs)) * S))
    # region labels by flood-filling closed line regions from seed points
    seeds = {'win_front': (850, 120), 'win_rear': (560, 110), 'win_quarter': (410, 105), 'mirror': (1030, 165),
             'door_front': (900, 320), 'door_rear': (560, 320), 'bumper_front': (1520, 420),
             'quarter': (250, 300), 'tail': (160, 165), 'headlight': (1400, 240), 'roof': (700, 30),
             'fender': (1150, 250), 'sill': (800, 456), 'rear_bumper': (40, 380), 'rear_bumper_low': (120, 420),
             'rear_bumper_up': (80, 250), 'a_pillar': (1100, 170), 'b_pillar': (690, 120)}
    names = list(seeds)
    lab = np.zeros(ink.shape, np.int32)
    for i, n in enumerate(names, 1):
        x, y = seeds[n]
        ff = ink * 255; m = np.zeros((ff.shape[0] + 2, ff.shape[1] + 2), np.uint8)
        if ff[y, x]:
            continue
        cv2.floodFill(ff, m, (x, y), 128)
        lab[(ff == 128) & (lab == 0)] = i
    # fill unlabeled (ink lines, small gaps) inside silhouette with nearest label
    idx = ndimage.distance_transform_edt(lab == 0, return_distances=False, return_indices=True)
    lab = lab[idx[0], idx[1]]
    lab[~sil] = 0
    Image.fromarray(lab.astype(np.uint8)).save(os.path.join(R, 'side_labels.png'))
    return dict(profile=prof, arches=arches, side_label_names=['none'] + names,
                side_map=dict(scale=S, x_tip=X_TIP, y_ground=Y_GND))


def front():
    # pinhole fit: (z, depth-from-front-tip, y_img) landmarks + width of front fenders
    obs = [(0.0, 0.96, 765), (0.21, 0.10, 712), (0.975, 1.12, 362), (1.48, 2.63, 220)]
    def res(p):
        F, D, hc, yc = p
        r = [(yc - F * (z - hc) / (D + d)) - y for z, d, y in obs]
        r.append((F / (D + 0.95) - 366 / 0.878) * 0.5)
        return r
    F, D, hc, yc = least_squares(res, [4000, 9, 0.8, 480]).x
    cx = 638.0
    im = np.array(Image.open(os.path.join(R, 'front_photo.jpg')).convert('RGB'))
    H, W = im.shape[:2]
    polys = {  # left half of photo (= vehicle RIGHT side), photo pixel coords
        'headlight': [(318, 445), (340, 446), (380, 460), (430, 471), (468, 481), (430, 489), (380, 492),
                      (340, 494), (332, 510), (348, 550), (337, 548), (302, 520), (300, 480), (305, 455)],
        'grille_upper': [(413, 547), (440, 547), (520, 554), (600, 561), (638, 563), (638, 578), (560, 575),
                         (470, 567), (420, 560)],
        'grille_lower': [(455, 624), (560, 618), (638, 616), (638, 702), (362, 702), (348, 694)],
        'fog': [(292, 575), (305, 590), (320, 618), (318, 640), (302, 690), (286, 690), (282, 620)],
    }
    json.dump(polys, open(os.path.join(R, 'front_polys.json'), 'w'), indent=1)
    names = list(polys)
    lab = np.zeros((H, W), np.uint8)
    for i, n in enumerate(names, 1):
        p = np.array(polys[n], np.int32)
        cv2.fillPoly(lab, [p], i)
        q = p.copy(); q[:, 0] = 2 * cx - q[:, 0]
        cv2.fillPoly(lab, [q], i)
    Image.fromarray(lab).save(os.path.join(R, 'front_labels.png'))
    # hood front edge (hood/bumper seam) in photo: y_img as function of x (left half)
    hood_edge = [(468, 482), (500, 485), (530, 488), (560, 485), (600, 482), (638, 481)]
    env = [(440, 230, 1.95), (420, 240, 1.85), (385, 280, 1.55), (362, 320, 1.30), (345, 360, 1.12),
           (338, 380, 1.0), (325, 410, 0.9), (312, 440, 0.9), (305, 470, 0.9), (300, 500, 0.9),
           (285, 530, 0.9), (276, 560, 0.92), (272, 600, 0.95), (271, 640, 0.95), (272, 680, 0.95),
           (276, 700, 0.9), (284, 712, 0.8)]
    envelope = [[float(hc - (y - yc) * (D + d) / F), float((cx - x) * (D + d) / F), d] for x, y, d in env]
    real_edge = [(230, 430), (275, 390), (350, 360), (390, 330), (406, 322), (425, 312), (455, 287),
                 (480, 272), (500, 269), (550, 266), (600, 267), (650, 271), (700, 275), (710, 280)]
    return dict(front_real_edge=real_edge, front_cam=dict(F=float(F), D=float(D), hc=float(hc), yc=float(yc), cx=cx, W=W, H=H),
                front_label_names=['none'] + names, hood_edge_px=hood_edge, front_envelope=envelope,
                emblem=dict(cx=640, cy=543, rx=38, ry=29))


if __name__ == '__main__':
    d = side(); d.update(front())
    json.dump(d, open(os.path.join(R, 'ref_data.json'), 'w'), indent=1)
    print('arches', d['arches']); print('cam', d['front_cam'])
