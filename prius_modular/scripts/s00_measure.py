"""
Stage 00 - measurements, coordinate frame, photo cameras.
Plain Python 3 (numpy, opencv-python, pillow). Writes prius_modular/00_global/{dimensions,sources,cameras}.json
and references/derived/blueprint_profile.json.

Coordinate frame (task 00): +X vehicle forward, +Y vehicle left, +Z up, 1 unit = 1 m.
Origin: ground plane, directly below the FRONT AXLE centre line, stock (unlifted) car.
"""
import json, os, csv
import numpy as np, cv2
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PH = os.path.join(ROOT, 'references', 'photos')
DER = os.path.join(ROOT, 'references', 'derived'); os.makedirs(DER, exist_ok=True)
OUT = os.path.join(ROOT, '00_global')

# ---------------------------------------------------------------- dimensions
SPEC = dict(length=4.540, width=1.760, height=1.475, wheelbase=2.700)
# blueprint landmark pixels (getoutlines side view, vehicle RIGHT side, front to image right)
BP = dict(x_front_tip=1601, x_rear_tip=8, x_front_axle=1265.5, x_rear_axle=324.5, y_ground=526, y_roof=9,
          wheel_r_px=(114.0, 109.7))
ovh_px_f = BP['x_front_tip'] - BP['x_front_axle']; ovh_px_r = BP['x_rear_axle'] - BP['x_rear_tip']
OVH_TOTAL = SPEC['length'] - SPEC['wheelbase']
OF = OVH_TOTAL * ovh_px_f / (ovh_px_f + ovh_px_r)     # ESTIMATED split of overhangs from blueprint ratio
OR = OVH_TOTAL - OF
ZS = SPEC['height'] / (BP['y_ground'] - BP['y_roof'])  # m per blueprint px vertically


def bp_x_to_X(x):
    x = np.asarray(x, float)
    return np.where(x >= BP['x_front_axle'], OF * (x - BP['x_front_axle']) / ovh_px_f,
           np.where(x >= BP['x_rear_axle'], -SPEC['wheelbase'] * (BP['x_front_axle'] - x) / (BP['x_front_axle'] - BP['x_rear_axle']),
                    -SPEC['wheelbase'] - OR * (BP['x_rear_axle'] - x) / ovh_px_r))


def bp_y_to_Z(y):
    return (BP['y_ground'] - np.asarray(y, float)) * ZS


def blueprint_profile():
    im = np.array(Image.open(os.path.join(PH, 'blueprint_side_getoutlines_CC_BY_4.png')).convert('L'))[:560]
    ink = (im < 140).astype(np.uint8)
    k = cv2.dilate(ink, np.ones((3, 3), np.uint8), 1)
    ff = k * 255; m = np.zeros((ff.shape[0] + 2, ff.shape[1] + 2), np.uint8)
    cv2.floodFill(ff, m, (0, 0), 128); sil = ff != 128
    rows = []
    for x in range(8, 1602, 2):
        c = np.where(sil[:, x])[0]
        if len(c):
            rows.append((float(bp_x_to_X(x)), float(bp_y_to_Z(c.min())), float(bp_y_to_Z(c.max())), x))
    rows.sort()
    # arch radii (first ink beyond tyre)
    arches = []
    for (cx, cy), axleX in (((BP['x_front_axle'], 414.5), 0.0), ((BP['x_rear_axle'], 414.5), -SPEC['wheelbase'])):
        rs = []
        for a in np.linspace(np.radians(20), np.radians(160), 40):
            for r in range(122, 200):
                x, y = int(cx + r * np.cos(a)), int(cy - r * np.sin(a))
                if ink[y, x]:
                    rs.append(r); break
        arches.append(dict(X=axleX, Zc=float(bp_y_to_Z(cy)), r=float(np.median(rs)) * ZS))
    return dict(note='blueprint silhouette mapped piecewise to spec dims; z_top/z_bot are silhouette extremes '
                     '(includes wheels where they protrude below body). Columns: X, z_top, z_bot, blueprint_px_x',
                rows=rows, arches=arches)


# ---------------------------------------------------------------- photo cameras (PnP)
def look_at_R(C, target):
    """OpenCV world->cam rotation for a camera at C looking at target, world up = +Z."""
    z = np.array(target, float) - np.array(C, float); z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.vstack([x, y, z])


def fit_pnp(name, size, pts3, pts2, guess_C, guess_target, f_range=(1500, 12000)):
    W, H = size
    R0 = look_at_R(guess_C, guess_target); rv0, _ = cv2.Rodrigues(R0); tv0 = -R0 @ np.array(guess_C, float)
    P3 = np.array(pts3, np.float64); P2 = np.array(pts2, np.float64)
    best = None
    for f in np.geomspace(*f_range, 160):
        K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
        ok, rv, tv = cv2.solvePnP(P3, P2, K, None, rv0.copy(), tv0.reshape(3, 1).copy(), useExtrinsicGuess=True,
                                  flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            continue
        rv, tv = cv2.solvePnPRefineLM(P3, P2, K, None, rv, tv)
        pr, _ = cv2.projectPoints(P3, rv, tv, K, None)
        err = np.sqrt(((pr.reshape(-1, 2) - P2) ** 2).sum(1)).mean()
        if best is None or err < best[0]:
            best = (err, f, rv, tv)
    err, f, rv, tv = best
    R, _ = cv2.Rodrigues(rv); C = (-R.T @ tv).ravel()
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
    pr, _ = cv2.projectPoints(P3, rv, tv, K, None)
    res = (pr.reshape(-1, 2) - P2).tolist()
    return dict(name=name, model='opencv_pinhole', W=W, H=H, fx=f, fy=f, cx=W / 2, cy=H / 2,
                R_world_to_cam=R.tolist(), t=tv.ravel().tolist(), cam_center_world=C.tolist(),
                mean_reproj_px=float(err), residuals_px=res, landmarks_3d=pts3, landmarks_px=pts2)


def main():
    prof = blueprint_profile()
    json.dump(prof, open(os.path.join(DER, 'blueprint_profile.json'), 'w'), indent=0)
    roof_X = float(bp_x_to_X(673))
    # landmark 3D estimates (ESTIMATED where noted in evidence.md)
    LM = {
        'front_wheel_centre_L': [0.0, 0.80, 0.305],          # loaded tyre radius ~0.305 (photo car), hub face Y~0.80
        'rear_wheel_centre_L': [-SPEC['wheelbase'], 0.80, 0.305],
        'front_tip_centre': [OF, 0.0, 0.44],                 # blueprint: bumper face foremost at z~0.42-0.45
        'rear_tip_centre': [-SPEC['wheelbase'] - OR, 0.0, 0.49],
        'roof_peak': [roof_X, 0.0, SPEC['height']],
    }
    side = fit_pnp('REAL_side_left_Dambrans_CC_BY_2', (1280, 853),
                   [LM['front_wheel_centre_L'], LM['rear_wheel_centre_L'], LM['front_tip_centre'],
                    LM['rear_tip_centre'], LM['roof_peak']],
                   [[291.5, 556.5], [982.5, 556.5], [96, 520], [1184, 508], [726, 264]],
                   guess_C=[-1.3, 9.0, 0.8], guess_target=[-1.3, 0.0, 0.6])
    # roof shark-fin antenna, rear-top corner: triangulated from the SIDE photo camera on plane Y=0
    # (side photo px (898, 271)) -> used as a high landmark for the 3/4 camera.
    FIN = [-2.4119, 0.0, 1.4626]
    # front-left 3/4 photo (same car/session). Emblem/plate/projector 3D positions are ESTIMATED from the
    # front photo camera (heights) and blueprint (depths).
    f3q = fit_pnp('REAL_front3q_left_Dambrans_CC_BY_2', (1280, 853),
                  [LM['front_wheel_centre_L'], LM['rear_wheel_centre_L'], [OF - 0.05, 0.0, 0.559],
                   [OF + 0.02, 0.0, 0.42], [OF - 0.2, 0.708, 0.368], FIN],
                  [[860, 712], [1182, 612], [466, 637.5], [469, 685], [720, 710], [983, 335]],
                  guess_C=[5.0, 4.0, 1.2], guess_target=[-0.5, 0.0, 0.6], f_range=(800, 9000))
    # (headlamp projector landmark dropped: its 3D depth is too uncertain, it alone raised the error to 15 px)
    print('f3q cam f=%.0f err=%.2fpx C=%s' % (f3q['fx'], f3q['mean_reproj_px'], np.round(f3q['cam_center_world'], 3)),
          np.round(f3q['residuals_px'], 1).tolist())
    # front photo: camera fitted in the archived experiment from 4 heights + fender width
    # (F=2476 px, 4.988 m in front of the bumper tip, 0.700 m high, principal point (638, 473.6)).
    F, D, hc, cx, cy = 2476.428, 4.98844, 0.69993, 638.0, 473.562
    C = [OF + D, 0.0, hc]
    R = [[0, -1, 0], [0, 0, -1], [-1, 0, 0]]      # world->cam: cam x = -Y(world), cam y = -Z, cam z = -X
    t = (-np.array(R) @ np.array(C)).tolist()
    front = dict(name='REAL_front_Dambrans_CC_BY_2', model='opencv_pinhole', W=1280, H=853, fx=F, fy=F, cx=cx, cy=cy,
                 R_world_to_cam=R, t=t, cam_center_world=C, mean_reproj_px=0.0,
                 note='fitted in archived experiment (4 height landmarks + fender width), camera assumed level and centred')
    cams = dict(frame='+X forward, +Y left, +Z up, metres; origin ground below front axle', cameras=[side, front, f3q])
    json.dump(cams, open(os.path.join(OUT, 'cameras.json'), 'w'), indent=1)
    dims = dict(
        frame=cams['frame'],
        spec_2017_us=dict(length=SPEC['length'], width_without_mirrors=SPEC['width'], height_stock=SPEC['height'],
                          wheelbase=SPEC['wheelbase'],
                          status='FACTORY (per README.ua.md, Toyota 2017 brochure); brochure URL returned HTTP 403 to this '
                                 'environment, so not re-read here. Cross-check: 2017 Prius listings 178.7 in / 69.3 in / '
                                 '58.1 in / 106.3 in = 4539 / 1760 / 1476 / 2700 mm.'),
        derived=dict(front_overhang=round(OF, 4), rear_overhang=round(OR, 4),
                     status='ESTIMATED: total overhang 1.840 m from spec, split by blueprint ratio'),
        blueprint_vertical_scale_m_per_px=ZS,
        track_front=1.530, track_rear=1.540, track_status='ESTIMATED: published listing (front 60.2 in); rear assumed',
        ground_clearance=0.130, ground_clearance_status='ESTIMATED: listing 5.1 in',
        stock_tyre='195/65R15 (radius 0.317 unloaded, ~0.305 loaded) ESTIMATED for Two/Three trims',
        arches=prof['arches'],
        side_camera_reproj_px=side['mean_reproj_px'],
    )
    json.dump(dims, open(os.path.join(OUT, 'dimensions.json'), 'w'), indent=1)
    # sources.json from manifest + local files
    srcs = []
    with open(os.path.join(ROOT, 'manifest.csv'), encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            srcs.append(dict(r))
    local = {
        'REAL_side_left_Dambrans_CC_BY_2.jpg': ('https://commons.wikimedia.org/wiki/File:Toyota_Prius_2016_(1).jpg', 'CC BY 2.0', 'Kārlis Dambrāns'),
        'REAL_front3q_left_Dambrans_CC_BY_2.jpg': ('https://commons.wikimedia.org/wiki/File:2016_Toyota_Prius.jpg', 'CC BY 2.0', 'Kārlis Dambrāns'),
        'REAL_front3q_right_far_Dambrans_CC_BY_2.jpg': ('https://commons.wikimedia.org/wiki/File:Toyota_Prius_2016_(2).jpg', 'CC BY 2.0', 'Kārlis Dambrāns'),
        'REAL_front3q_right_ZVW50L_Dambrans_CC_BY_2.jpg': ('https://commons.wikimedia.org/wiki/File:2016_Toyota_Prius_(ZVW50L)_Hybrid_liftback_(2016-04-02)_01.jpg', 'CC BY 2.0', 'Kārlis Dambrāns'),
        'REAL_front_Dambrans_CC_BY_2.jpg': ('https://commons.wikimedia.org/wiki/File:Toyota_Prius_2016_fv.jpg', 'CC BY 2.0', 'Kārlis Dambrāns'),
        'REAL_front_garage_Mariordo_CC_BY_SA_4.jpg': ('https://commons.wikimedia.org/wiki/File:2016_Prius_4th_gen_BSB_2635.jpg', 'CC BY-SA 4.0', 'Mariordo (Mario Roberto Durán Ortiz)'),
        'REAL_front_red_JDM_Negawa_CC_BY_SA_4.jpg': ('https://commons.wikimedia.org/wiki/File:TOYOTA_Prius_Front_by_Emotional-Led_New.jpg', 'CC BY-SA 4.0', 'Kotaro Negawa'),
        'REAL_rear3q_Hildebrand_CC_BY_SA_4.jpg': ('https://commons.wikimedia.org/wiki/File:2016_Toyota_Prius_rear.JPG', 'CC BY-SA 4.0', 'Ryan Hildebrand'),
        'blueprint_side_getoutlines_CC_BY_4.png': ('https://getoutlines.com/blueprints/19538/2016-toyota-prius-tag-blueprints', 'CC BY 4.0', 'getoutlines.com'),
    }
    files = [dict(local_file='references/photos/' + k, source=v[0], license=v[1], author=v[2],
                  kind='perspective photograph' if k.startswith('REAL') else 'schematic side drawing (orthographic-like)',
                  downloaded='2026-12-02 (1280 px thumbnail)' if k.startswith('REAL') and 'fv' not in v[0] else 'prior session')
             for k, v in local.items()]
    json.dump(dict(local_files=files, manifest=srcs), open(os.path.join(OUT, 'sources.json'), 'w'), indent=1, ensure_ascii=False)
    print('OF', OF, 'OR', OR, 'ZS', ZS, 'roofX', roof_X)
    print('side cam f=%.0f err=%.2fpx C=%s' % (side['fx'], side['mean_reproj_px'], np.round(side['cam_center_world'], 3)))
    print('residuals', np.round(side['residuals_px'], 1).tolist())


if __name__ == '__main__':
    main()
