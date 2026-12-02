"""Stage 01 - low/mid-poly body shell (envelope only: no doors, lamps, bumper detail).
    blender -b -P scripts/s01_build_shell.py -- [--render] [--fitcam] [--quick]
Master geometry = 'Shell_Cage' (half cage, live Mirror(Y) + Subdivision). The separate part objects
(Shell_Front_Volume, Shell_Cabin_Lower, Shell_Rear_Volume, Shell_Roof, Shell_Glass, Shell_Wheel_Wells) are
generated from it and stay independently editable."""
import bpy, bmesh, math, os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vcs_common import *
from mathutils import Vector, Matrix

ARGS = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
DER = os.path.join(ROOT, 'references', 'derived'); OUT = os.path.join(ROOT, '01_body_shell')
dims = load_json('00_global', 'dimensions.json'); cams = load_json('00_global', 'cameras.json')
PRM = json.load(open(os.path.join(OUT, 'shell_params.json')))
OF = dims['derived']['front_overhang']; OR = dims['derived']['rear_overhang']; WB = dims['spec_2017_us']['wheelbase']
X_FRONT, X_REAR = OF, -WB - OR
BP = np.array(json.load(open(os.path.join(DER, 'blueprint_profile.json')))['rows'])
DLO = np.array(json.load(open(os.path.join(DER, 'blueprint_dlo.json')))['rows'])
ARCHES = dims['arches']


# ------------------------------------------------------------------ 1-D profile helpers
def smooth_series(x, y, grid, sigma, median=0.0):
    v = np.interp(grid, x, y)
    step = grid[1] - grid[0]
    if median > 0:
        k = max(1, int(median / step / 2))
        v = np.array([np.median(v[max(0, i - k):i + k + 1]) for i in range(len(v))])
    k = max(1, int(sigma / step))
    ker = np.exp(-0.5 * (np.arange(-3 * k, 3 * k + 1) / k) ** 2); ker /= ker.sum()
    return np.convolve(np.pad(v, 3 * k, mode='edge'), ker, mode='valid')


GRID = np.arange(X_REAR - 0.02, X_FRONT + 0.02, 0.002)
ZT_G = smooth_series(BP[:, 0], BP[:, 1], GRID, 0.02, median=0.16)       # median removes antenna fin / wipers
zb_raw = BP[:, 2].copy()
for A in ARCHES:                                                         # remove wheels from bottom line
    zb_raw[np.abs(BP[:, 0] - A['X']) < 0.48] = np.nan
ok = ~np.isnan(zb_raw)
ZB_G = smooth_series(BP[ok, 0], zb_raw[ok], GRID, 0.03)
ZB_G = np.maximum(ZB_G, 0.13 - 0.0 * GRID)                                # never below ground clearance mid-body


def ZT(X): return float(np.interp(X, GRID, ZT_G))
def ZB(X): return float(np.interp(X, GRID, ZB_G))


# belt (DLO bottom) from blueprint inside the DLO, extended to front/rear
dlo_x = DLO[:, 0]
# belt: robust quadratic fit to the DLO bottom (removes pillar gaps / ink noise)
_c = np.polyfit(dlo_x, DLO[:, 1], 2); dlo_b = np.polyval(_c, dlo_x)
# DLO top: running max over +-0.25 m (bridges the B-pillar gap)
dlo_t = np.array([DLO[np.abs(dlo_x - x) < 0.25, 2].max() for x in dlo_x])
_belt_pts = [(X_REAR, 0.80), (PRM['x_rear_glass_end'] - 0.1, 1.03)] + \
            [(float(a), float(b)) for a, b in zip(dlo_x[::4], dlo_b[::4])] + \
            [(PRM['x_cowl'] - 0.05, 0.90), (0.2, 0.80), (0.6, 0.70), (X_FRONT, 0.47)]
_belt_pts.sort()
ZBELT_G = smooth_series(np.array([p[0] for p in _belt_pts]), np.array([p[1] for p in _belt_pts]), GRID, 0.06)


def ZBELT(X):
    crown = tab(PRM['hood_crown_table'], X) if 'hood_crown_table' in PRM else PRM['hood_crown']
    return min(float(np.interp(X, GRID, ZBELT_G)), ZT(X) - max(crown, 0.02))


def ZDLO_TOP(X):
    if dlo_x[0] <= X <= dlo_x[-1]:
        return float(np.interp(X, dlo_x, smooth_series(dlo_x, dlo_t, dlo_x, 0.05)))
    return ZT(X) - 0.05


def tab(t, v):
    t = np.array(t); return float(np.interp(v, t[:, 0], t[:, 1]))


def W_LOW(z):
    return tab(PRM['w_low_table'], z) * float(np.interp(z, PRM['w_fit']['z'], PRM['w_fit']['k']))


def plan_f(X, z):
    dn = X_FRONT - X; dt = X - X_REAR; f = 1.0
    An = tab(PRM['nose_A'], z); At = tab(PRM['tail_A'], z); pn = tab(PRM['nose_p'], z)
    if dn < An:
        t = 1 - dn / An; f *= max(0.0, 1 - t ** pn) ** (1 / pn)
    if dt < At:
        t = 1 - dt / At; f *= max(0.0, 1 - t ** PRM['tail_p']) ** (1 / PRM['tail_p'])
    return max(f, 0.04)


def section(X):
    """half cross-section control points (y >= 0), bottom centre -> top centre. 11 points."""
    zb, zt = ZB(X), ZT(X); zbl = min(ZBELT(X), zt - 0.02)
    gh = zt - zbl                                             # greenhouse height
    s = min(1.0, max(0.0, (gh - 0.10) / 0.15)); s = s * s * (3 - 2 * s)
    wb = min(PRM['belt_halfwidth'], W_LOW(zbl))
    P = []
    P.append((0.0, zb)); P.append((0.5 * W_LOW(zb), zb)); P.append((W_LOW(zb) - 0.045, zb + 0.004))
    z3 = zb + 0.08; P.append((W_LOW(z3), z3))
    z4 = zb + 0.45 * (zbl - zb); P.append((W_LOW(z4), z4))
    z5 = zbl - 0.07 if zbl - zb > 0.2 else zb + 0.8 * (zbl - zb); P.append((W_LOW(z5), z5))
    P.append((wb, zbl))
    # greenhouse variant
    z8 = min(max(ZDLO_TOP(X), zbl + 0.6 * gh), zt - 0.03)
    z7 = zbl + 0.5 * (z8 - zbl)
    gk = PRM.get('gh_k', 1.0)
    g = [((PRM['greenhouse_mid_halfwidth'] + (wb - 0.785) * 0.5) * gk, z7), (PRM['roof_edge_halfwidth'] * gk, z8),
         (0.55 * PRM['roof_edge_halfwidth'] * gk, zt - 0.008)]
    # hood / deck variant (low crown)
    h = [(0.93 * wb, zbl + 0.45 * gh), (0.68 * wb, zbl + 0.85 * gh), (0.36 * wb, zt - 0.02 * gh)]
    for (gx, gz), (hx, hz) in zip(g, h):
        P.append((gx * s + hx * (1 - s), gz * s + hz * (1 - s)))
    P.append((0.0, zt))
    return [(x * plan_f(X, z), z) for x, z in P]


def stations():
    key = [PRM[k] for k in ('x_cowl', 'x_ws_top', 'x_roof_end', 'x_rear_glass_end', 'x_rear_split',
                            'x_front_split', 'x_dlo_front', 'x_dlo_rear')]
    xs = list(np.linspace(X_REAR + 0.004, X_REAR + 0.35, 8)) + list(np.arange(X_REAR + 0.40, X_FRONT - 0.55, 0.11)) + \
        list(np.linspace(X_FRONT - 0.50, X_FRONT - 0.004, 9)) + key
    xs = sorted(set(round(x, 4) for x in xs))
    out = []
    for x in xs:
        if out and x - out[-1] < 0.035 and x not in [round(k, 4) for k in key]:
            continue
        out.append(x)
    return out


# ------------------------------------------------------------------ build
def face_group(Xa, Xb, k):
    """material index for cage face between stations Xa>Xb (Xa forward) and section points k..k+1."""
    Xm = 0.5 * (Xa + Xb)
    if k >= 8:                                           # top band
        if PRM['x_ws_top'] < Xm < PRM['x_cowl']:
            return 4                                     # windshield
        if PRM['x_rear_glass_end'] < Xm < PRM['x_roof_end']:
            return 4                                     # rear glass
        if PRM['x_roof_end'] <= Xm <= PRM['x_ws_top']:
            return 3                                     # roof
    if 6 <= k <= 7 and PRM['x_dlo_rear'] < Xm < PRM['x_dlo_front']:
        return 4                                         # side glass
    if k >= 8 and PRM['x_rear_split'] < Xm < PRM['x_cowl']:
        return 3
    if Xm > PRM['x_front_split']:
        return 0 if (k < 6 or Xm > PRM['x_cowl']) else 3
    if Xm < PRM['x_rear_split']:
        return 2
    return 1 if k < 6 else 3                             # pillars / roof rails painted with the roof


def build_cage():
    bm = bmesh.new(); rows = []
    for X in stations():
        rows.append((X, [bm.verts.new((X, y, z)) for y, z in section(X)]))
    rows.sort(key=lambda r: -r[0])                       # front -> rear
    n = len(rows[0][1])
    for (Xa, A), (Xb, B) in zip(rows[:-1], rows[1:]):
        for k in range(n - 1):
            f = bm.faces.new((A[k], B[k], B[k + 1], A[k + 1])); f.material_index = face_group(Xa, Xb, k)
    # end caps (half), on the centre plane they are closed by the mirror
    for X, R in (rows[0], rows[-1]):
        f = bm.faces.new(R if X < 0 else list(reversed(R))); f.material_index = 0 if X > 0 else 2
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    # creases: shoulder/belt line (point 6) and sill (point 3) along the length
    cl = bm.edges.layers.float.get('crease_edge') or bm.edges.layers.float.new('crease_edge')
    for (Xa, A), (Xb, B) in zip(rows[:-1], rows[1:]):
        for k, c in ((6, PRM['crease_belt']), (3, PRM['crease_sill'])):
            e = bm.edges.get((A[k], B[k]))
            if e:
                e[cl] = c
    return bm


MATS = {}


def materials():
    MATS['clay'] = mat('Shell_Clay', (0.55, 0.56, 0.58), rough=0.45, coat=0.4)
    MATS['glass'] = mat('Shell_Glass_Dark', (0.02, 0.025, 0.03), rough=0.05, coat=1.0)
    MATS['well'] = mat('Shell_Wheel_Well', (0.02, 0.02, 0.02), rough=0.9)
    MATS['tyre'] = mat('Placeholder_Tyre', (0.03, 0.03, 0.03), rough=0.85)
    MATS['rim'] = mat('Placeholder_Rim', (0.35, 0.36, 0.38), rough=0.35, metal=0.8)
    MATS['ground'] = mat('Ground', (0.55, 0.56, 0.58), rough=0.9)


def main():
    sc = reset_scene(); materials()
    C_sh = coll('01_Body_Shell'); C_master = coll('01_Shell_Master_Cage', C_sh); C_cut = coll('01_Arch_Cutters', C_sh)
    C_ph = coll('01_Placeholder_Wheels_NOT_STAGE_06'); C_cam = coll('01_Cameras'); C_pc = coll('01_Photo_Cameras_PERSPECTIVE')
    bm = build_cage()
    cage = obj_from_bm(bm, 'Shell_Cage', C_master)
    for m in ('front', 'cabin', 'rear', 'roof', 'glass'):
        cage.data.materials.append(MATS['glass'] if m == 'glass' else MATS['clay'])
    mm = cage.modifiers.new('Mirror_Y', 'MIRROR'); mm.use_axis = (False, True, False); mm.use_clip = True
    mm.use_mirror_merge = True; mm.merge_threshold = 1e-4
    sd = cage.modifiers.new('Subdivision', 'SUBSURF'); sd.levels = 2; sd.render_levels = 2
    cage['note'] = 'MASTER half cage. Edit vertices (symmetry via Mirror). Re-run s01_build_shell.py to regenerate parts.'
    # ---- parts from evaluated cage
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(cage.evaluated_get(dg))
    names = ['Shell_Front_Volume', 'Shell_Cabin_Lower', 'Shell_Rear_Volume', 'Shell_Roof', 'Shell_Glass']
    parts = {}
    for i, nm in enumerate(names):
        b2 = bmesh.new(); b2.from_mesh(me)
        bmesh.ops.delete(b2, geom=[f for f in b2.faces if f.material_index != i], context='FACES')
        for f in b2.faces:
            f.material_index = 0
        ob = obj_from_bm(b2, nm, C_sh, MATS['glass'] if i == 4 else MATS['clay'])
        for p in ob.data.polygons:
            p.use_smooth = True
        parts[nm] = ob
    bpy.data.meshes.remove(me)
    cage.hide_render = True; cage.hide_set(True)
    # ---- wheel arches: live boolean cutters + liner objects
    bmw = bmesh.new()
    for A in ARCHES:
        r = A['r']
        for s in (1, -1):
            y0, y1 = s * PRM['arch_inner_y'], s * 1.2
            mat_ = Matrix.Translation((A['X'], (y0 + y1) / 2, A['Zc'])) @ Matrix.Rotation(math.pi / 2, 4, 'X')
            b = bmesh.new()
            bmesh.ops.create_cone(b, cap_ends=True, segments=72, radius1=r, radius2=r, depth=abs(y1 - y0), matrix=mat_)
            co = obj_from_bm(b, 'Arch_Cutter_%s_%s' % ('F' if A['X'] == 0 else 'R', 'L' if s > 0 else 'R'), C_cut)
            co.display_type = 'WIRE'; co.hide_render = True
            # liner: inner cylinder surface (open) + inner wall
            segs = 48; ring0 = []; ring1 = []
            for i in range(segs + 1):
                a = math.radians(-15) + math.radians(210) * i / segs
                x = A['X'] + r * math.cos(a); z = A['Zc'] + r * math.sin(a)
                ring0.append(bmw.verts.new((x, s * PRM['arch_inner_y'], z)))
                yo = max(PRM['arch_inner_y'] + 0.05, W_LOW(max(z, 0.14)) * plan_f(x, max(z, 0.14)) - 0.012)
                ring1.append(bmw.verts.new((x, s * yo, z)))
            for i in range(segs):
                bmw.faces.new((ring0[i], ring0[i + 1], ring1[i + 1], ring1[i]))
            c = bmw.verts.new((A['X'], s * PRM['arch_inner_y'], A['Zc'] - 0.05))
            for i in range(segs):
                bmw.faces.new((c, ring0[i + 1], ring0[i]))
    wells = obj_from_bm(bmw, 'Shell_Wheel_Wells', C_sh, MATS['well'])
    for nm in ('Shell_Front_Volume', 'Shell_Cabin_Lower', 'Shell_Rear_Volume'):
        b = parts[nm].modifiers.new('Wheel_Arches', 'BOOLEAN'); b.operation = 'DIFFERENCE'; b.solver = 'EXACT'
        b.operand_type = 'COLLECTION'; b.collection = C_cut; b.use_hole_tolerant = True
    C_cut.hide_render = True
    bpy.context.view_layer.layer_collection.children['01_Body_Shell'].children['01_Arch_Cutters'].hide_viewport = True
    # ---- placeholder stock wheels (visual context only)
    for A, tr in ((ARCHES[0], dims['track_front']), (ARCHES[1], dims['track_rear'])):
        for s in (1, -1):
            b = bmesh.new(); r = 0.305
            m_ = Matrix.Translation((A['X'], s * (tr / 2), r)) @ Matrix.Rotation(math.pi / 2, 4, 'X')
            bmesh.ops.create_cone(b, cap_ends=True, segments=48, radius1=r, radius2=r, depth=0.195, matrix=m_)
            t = obj_from_bm(b, 'Placeholder_Tyre_%s%s' % ('F' if A['X'] == 0 else 'R', 'L' if s > 0 else 'R'), C_ph, MATS['tyre'])
            b = bmesh.new()
            m_ = Matrix.Translation((A['X'], s * (tr / 2 + 0.10), r)) @ Matrix.Rotation(math.pi / 2, 4, 'X')
            bmesh.ops.create_cone(b, cap_ends=True, segments=48, radius1=0.19, radius2=0.19, depth=0.01, matrix=m_)
            obj_from_bm(b, t.name.replace('Tyre', 'Rim'), C_ph, MATS['rim'])
    bmg = bmesh.new(); bmesh.ops.create_grid(bmg, x_segments=1, y_segments=1, size=14)
    g = obj_from_bm(bmg, 'Ground', C_ph, MATS['ground']); g.location = (-1.3, 0, 0)
    # ---- cameras
    std = standard_cameras(C_cam)
    pcs = {c['name']: photo_camera(c, C_pc) for c in cams['cameras']}
    setup_render(sc)
    for o in bpy.data.objects:
        o['stage'] = '01'
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, 'BodyShell.blend'), compress=True)
    shells = [o for o in C_sh.objects if o.type == 'MESH' and not o.name.startswith('Arch_')]
    rd = os.path.join(OUT, 'renders'); os.makedirs(rd, exist_ok=True)
    if '--fitcam' in ARGS:
        for o in list(C_ph.objects):
            o.hide_render = True
        sc.cycles.samples = 4; sc.cycles.use_denoising = False
        for n, c in pcs.items():
            render(sc, c, os.path.join(rd, 'fit', 'raw_' + n + '.png'), c['W'], c['H'], transparent=True)
    if '--render' in ARGS:
        q = '--quick' in ARGS
        sc.cycles.samples = 16 if q else 64
        for k, cam in std.items():
            render(sc, cam, os.path.join(rd, f'01_{k}.png'), 1200, 750)
        wireframe_render(sc, shells, std['FRONT_3Q'], os.path.join(rd, '01_WIREFRAME.png'), thickness=0.0025)
        # cage wireframe (master editing cage)
        cage.hide_render = False; cage.hide_set(False)
        saved = [(o, o.hide_render) for o in shells]
        for o, _ in saved:
            o.hide_render = True
        cage.modifiers['Subdivision'].show_render = False
        wireframe_render(sc, [cage], std['FRONT_3Q'], os.path.join(rd, '01_WIREFRAME_CAGE.png'), thickness=0.005)
        cage.modifiers['Subdivision'].show_render = True
        cage.hide_render = True; cage.hide_set(True)
        for o, h in saved:
            o.hide_render = h
        # exploded parts view
        offs = {'Shell_Roof': (0, 0, 0.55), 'Shell_Glass': (0, 0, 0.28), 'Shell_Front_Volume': (0.6, 0, 0),
                'Shell_Rear_Volume': (-0.6, 0, 0), 'Shell_Wheel_Wells': (0, 0, -0.0)}
        for o in C_ph.objects:
            o.hide_render = o.name != 'Ground'
        for n, d in offs.items():
            bpy.data.objects[n].location = d
        exp_cam = add_camera('Cam_EXPLODED', (3.6, -4.6, 2.6), (-1.1, 0, 0.6), lens=30, collection=C_cam)
        render(sc, exp_cam, os.path.join(rd, '01_PARTS_EXPLODED.png'), 1200, 750)
        for n in offs:
            bpy.data.objects[n].location = (0, 0, 0)
        for o in C_ph.objects:
            o.hide_render = False
        # photo-camera overlays (transparent)
        g.hide_render = True
        for n, c in pcs.items():
            render(sc, c, os.path.join(rd, 'raw_overlay_' + n + '.png'), c['W'], c['H'], transparent=True)
        # clay model seen through the calibrated 3/4 photo camera (for side-by-side with the photo)
        c34 = pcs['REAL_front3q_left_Dambrans_CC_BY_2']
        render(sc, c34, os.path.join(rd, 'raw_clay_REAL_front3q_left_Dambrans_CC_BY_2.png'), c34['W'], c34['H'])
        g.hide_render = False
        sc.render.resolution_x, sc.render.resolution_y = 1200, 750
        sc.camera = std['FRONT_3Q']
        bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, 'BodyShell.blend'), compress=True)
    print('STATIONS', len(stations()), 'CAGE_VERTS', len(cage.data.vertices),
          {n: len(o.data.polygons) for n, o in parts.items()})
    print('DONE01')


main()
