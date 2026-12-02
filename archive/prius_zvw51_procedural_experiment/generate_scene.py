"""
Toyota Prius XW50 (ZVW51, 2016-2018 pre-facelift) - reference-driven *approximate*
visualisation scene with an independent, replaceable FRONT BUMPER.

Shape sources (see README / reference/):
  * side silhouette + panel/glass/lamp outlines: getoutlines.com "2016 Toyota Prius" side
    blueprint (CC BY 4.0), processed by prep_reference.py
  * cross-section envelope + front-face features (headlights, grilles, fog lamps, emblem,
    hood edge): Wikimedia Commons photo "Toyota Prius 2016 fv.jpg" (K. Dambrans, CC BY 2.0)
    with a fitted pinhole camera (prep_reference.py)

Run (headless):
    python3 prep_reference.py           # once, needs numpy/opencv/scipy/pillow
    blender -b -P generate_scene.py -- --out <dir> [--render] [--export] [--overlay] [--quick]

This is NOT a CAD-accurate model. No top-view drawing was available: plan-view rounding of
nose/tail is estimated and checked only against the front photo.

Vehicle coordinate system (VCS)
    origin : ground, directly below the FRONT AXLE centre, stock ride height / stock tyres
    +X left (US driver side), +Y rearward (front points to -Y), +Z up
    metres in .blend, millimetres in OBJ/STL exports.
"Body_Root" lifts the body for the lift kit + bigger tyres; exports temporarily zero it.
"""
import bpy, bmesh, math, sys, os, argparse, json
import numpy as np
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree

HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(HERE, 'reference')
RD = json.load(open(os.path.join(REF, 'ref_data.json')))

# --------------------------------------------------------------------------
# PARAMETERS
# --------------------------------------------------------------------------
P = dict(
    width=1.760, track_front=1.530, track_rear=1.540,
    stock_tyre_radius=0.3172,          # 195/65R15
    lift=0.038,
    tyre_width=0.215, tyre_aspect=0.65, rim_in=16,   # 215/65R16 A/T (assumed from photo)
    arch_inner_x=0.47, arch_extra_r=0.0,
    # FRONT BUMPER (editable)
    bumper_shell_t=0.003, flange_t=0.0025, opening_depth=0.045,
    emblem_w=0.155, emblem_h=0.118,
)
P['tyre_radius'] = P['rim_in'] * 0.0254 / 2 + P['tyre_width'] * P['tyre_aspect']
P['body_raise'] = P['lift'] + (P['tyre_radius'] - P['stock_tyre_radius'])
ARCH_F, ARCH_R = RD['arches']
FA = ARCH_F['L']                     # front axle, distance from front tip (blueprint)
RA = ARCH_R['L']
PROF = np.array(RD['profile'])       # L, z_top, z_bot
LEN = float(PROF[-1, 0])
P['front_overhang'] = FA; P['wheelbase'] = RA - FA; P['length'] = LEN


def L2Y(L):
    return L - FA


# --------------------------------------------------------------------------
# PROFILES
# --------------------------------------------------------------------------
def _smooth(Ls, Vs, sigma):
    g = np.arange(-0.05, LEN + 0.05, 0.001)
    v = np.interp(g, Ls, Vs)
    k = max(1, int(sigma / 0.001))
    ker = np.exp(-0.5 * (np.arange(-3 * k, 3 * k + 1) / k) ** 2); ker /= ker.sum()
    v = np.convolve(np.pad(v, 3 * k, mode='edge'), ker, mode='valid')
    return lambda L: float(np.interp(L, g, v))


def tab(t, sigma=0.03):
    return _smooth(np.array([a for a, b in t]), np.array([b for a, b in t]), sigma)


ZTOP = _smooth(PROF[:, 0], PROF[:, 1], 0.022)
ZBOT = _smooth(PROF[:, 0], PROF[:, 2], 0.03)
# belt line: fender top / window (DLO) bottom, from blueprint window regions
ZBELT = tab([(0.0, 0.40), (0.15, 0.62), (0.45, 0.74), (0.8, 0.82), (1.12, 0.905), (1.40, 0.915),
             (1.66, 0.925), (2.55, 0.970), (2.65, 0.995), (3.25, 1.047), (3.53, 1.072), (3.95, 1.08),
             (4.25, 1.07), (4.42, 1.0), (LEN, 0.80)], 0.04)
# half-width of lower body vs absolute z (front photo envelope, mid-body)
WLOW = tab([(0.05, 0.78), (0.12, 0.83), (0.20, 0.866), (0.30, 0.878), (0.45, 0.880), (0.65, 0.874),
            (0.85, 0.862), (1.10, 0.845)], 0.03)
WBELT = 0.795
# greenhouse half-width vs height above belt (front photo A-pillar/roof envelope)
WGH = tab([(0.0, 0.775), (0.05, 0.745), (0.15, 0.705), (0.25, 0.672), (0.35, 0.622), (0.45, 0.56),
           (0.60, 0.50)], 0.02)
# plan rounding of nose: length over which the body reaches full width, per height
NOSE_AF = tab([(0.0, 0.60), (0.20, 0.66), (0.45, 0.68), (0.55, 0.70), (0.65, 0.76), (0.75, 0.90),
               (0.85, 1.10), (1.0, 1.30)], 0.03)
TAIL_AR = tab([(0.0, 0.30), (0.5, 0.30), (0.75, 0.34), (0.95, 0.42), (1.1, 0.55)], 0.03)
# front fender/hood are narrower than the doors at upper heights (photo)
def front_taper(L, z):
    s = min(1.0, max(0.0, (z - 0.45) / 0.15))
    t = min(1.0, max(0.0, (L - 0.95) / 0.75))
    return 1.0 - s * 0.09 * (1 - t * t * (3 - 2 * t))


_FIT_FN = os.path.join(REF, 'front_fit.json')
FIT = json.load(open(_FIT_FN)) if os.path.exists(_FIT_FN) else {'z': [0, 2], 'k': [1, 1]}


def front_fit(L, z):
    """width correction of the front end, fitted to the photo silhouette (fit_front.py)."""
    k = float(np.interp(z, FIT['z'], FIT['k']))
    w = 1.0 if L < 0.75 else max(0.0, 1 - (L - 0.75) / 0.30)
    return 1 + (k - 1) * w


def cap_h(L):
    """crown height of hood / windshield / roof / hatch."""
    return float(np.interp(L, [0, 0.4, 1.1, 1.6, 2.2, 3.4, 4.2, LEN], [0.02, 0.035, 0.04, 0.055, 0.065, 0.06, 0.04, 0.02]))


def superell(L, A, p):
    if L >= A:
        return 1.0
    t = max(0.0, 1 - L / A)
    return max(0.0, 1 - t ** p) ** (1 / p)


def half_w(L, z):
    zbl = ZBELT(L)
    dz = z - zbl
    wl = WLOW(z)
    if dz <= -0.10:
        w = wl
    elif dz <= 0.0:
        s = (dz + 0.10) / 0.10; s = s * s * (3 - 2 * s)
        w = wl * (1 - s) + min(WBELT, wl) * s
    else:
        w = min(WGH(dz), WBELT)
    w *= front_taper(L, z)
    w *= front_fit(L, z)
    w *= superell(L, NOSE_AF(z), 2.3)
    w *= superell(LEN - L, TAIL_AR(z), 3.0)
    return w


N_SIDE, N_CAP, N_FLOOR = 70, 40, 6


def half_section(L):
    zb_, zt_ = ZBOT(L), ZTOP(L)
    c = min(cap_h(L), 0.45 * (zt_ - zb_))
    zsh = zt_ - c
    pts = []
    w0 = half_w(L, zb_ + 1e-4)
    for i in range(N_FLOOR):
        pts.append((w0 * i / N_FLOOR, zb_))
    # side: grid rows anchored to the belt line so the shoulder stays clean
    zbl = ZBELT(L)
    zs = []
    if zsh > zbl + 0.01:
        segs = [(zb_, zbl - 0.10, 34, 'cos'), (zbl - 0.10, zbl, 14, 'lin'), (zbl, zsh, 22, 'lin')]
    else:
        zB = min(zbl - 0.10, zsh - 0.05)
        segs = [(zb_, zB, 34, 'cos'), (zB, zsh, 36, 'lin')]
    for k, (z0, z1, n, mode) in enumerate(segs):
        for i in range(0 if k == 0 else 1, n + 1):
            t = i / n
            if mode == 'cos':
                t = 0.5 - 0.5 * math.cos(math.pi * t) if k == 0 else t
                t = math.sin(t * math.pi / 2) if False else t
            zs.append(z0 + (z1 - z0) * t)
    for z in zs:
        pts.append((half_w(L, z), z))
    wsh = pts[-1][0]
    n = 2.4
    for i in range(1, N_CAP + 1):
        th = (math.pi / 2) * i / N_CAP
        x = wsh * max(0.0, math.cos(th)) ** (2 / n)
        z = zsh + c * math.sin(th) ** (2 / n)
        pts.append((x, z))
    pts[-1] = (0.0, zt_)
    return pts


def L_samples():
    Ls = list(np.concatenate([np.linspace(0, 0.06, 13)[:-1], np.arange(0.06, LEN - 0.06, 0.012),
                              np.linspace(LEN - 0.06, LEN, 13)]))
    return Ls


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def new_obj(name, me, coll, parent=None):
    ob = bpy.data.objects.new(name, me)
    coll.objects.link(ob)
    if parent:
        ob.parent = parent
    return ob


def coll(name, parent=None):
    c = bpy.data.collections.new(name)
    (parent or bpy.context.scene.collection).children.link(c)
    return c


def mesh_from_bm(bm, name):
    me = bpy.data.meshes.new(name); bm.to_mesh(me); me.update(); return me


def apply_mods(ob):
    bpy.context.view_layer.objects.active = ob
    for o in bpy.context.view_layer.objects:
        o.select_set(False)
    ob.select_set(True)
    for m in list(ob.modifiers):
        bpy.ops.object.modifier_apply(modifier=m.name)


def shade_smooth(ob, angle=35):
    for p in ob.data.polygons:
        p.use_smooth = True
    try:
        bpy.context.view_layer.objects.active = ob
        ob.select_set(True)
        bpy.ops.object.shade_smooth_by_angle(angle=math.radians(angle))
        ob.select_set(False)
    except Exception:
        pass


# --------------------------------------------------------------------------
# REFERENCE LOOKUPS
# --------------------------------------------------------------------------
def _load_labels(fn):
    img = bpy.data.images.load(os.path.join(REF, fn), check_existing=True)
    w, h = img.size
    a = np.empty(w * h * 4, np.float32); img.pixels.foreach_get(a)
    a = (a.reshape(h, w, 4)[::-1, :, 0] * 255 + 0.5).astype(np.int32)   # flip to image rows
    return a


SIDE_LAB = None; FRONT_LAB = None
SIDE_NAMES = RD['side_label_names']; FRONT_NAMES = RD['front_label_names']
SM = RD['side_map']; CAM = RD['front_cam']


def side_label(L, z):
    x = int(round(SM['x_tip'] - L / SM['scale'])); y = int(round(SM['y_ground'] - z / SM['scale']))
    if 0 <= y < SIDE_LAB.shape[0] and 0 <= x < SIDE_LAB.shape[1]:
        return SIDE_NAMES[SIDE_LAB[y, x]]
    return 'none'


def front_px(X, L, z):
    d = CAM['D'] + L
    return CAM['cx'] - CAM['F'] * abs(X) / d, CAM['yc'] - CAM['F'] * (z - CAM['hc']) / d


def front_label(X, L, z):
    u, v = front_px(X, L, z)
    u, v = int(round(u)), int(round(v))
    if 0 <= v < FRONT_LAB.shape[0] and 0 <= u < FRONT_LAB.shape[1]:
        return FRONT_NAMES[FRONT_LAB[v, u]]
    return 'none'


HOOD_EDGE = np.array(RD['hood_edge_px'], float)


def above_hood_edge(X, L, z):
    u, v = front_px(X, L, z)
    if u < HOOD_EDGE[0, 0]:
        return None
    return v < np.interp(u, HOOD_EDGE[:, 0], HOOD_EDGE[:, 1]) - 1.0


def front_ray(u, v):
    """camera ray through photo pixel (u, v), in VCS (stock)."""
    o = Vector((0.0, L2Y(-CAM['D']), CAM['hc']))
    d = Vector(((u - CAM['cx']) / CAM['F'], 1.0, -(v - CAM['yc']) / CAM['F'])).normalized()
    return o, d


# --------------------------------------------------------------------------
# MATERIALS
# --------------------------------------------------------------------------
def mat_principled(name, color, rough=0.5, metal=0.0, coat=0.0, coat_rough=0.1,
                   transmission=0.0, emission=None, estrength=0.0, ior=1.45, alpha=1.0):
    m = bpy.data.materials.new(name); m.use_nodes = True
    b = m.node_tree.nodes['Principled BSDF']
    b.inputs['Base Color'].default_value = (*color, 1)
    b.inputs['Roughness'].default_value = rough
    b.inputs['Metallic'].default_value = metal
    b.inputs['Coat Weight'].default_value = coat
    b.inputs['Coat Roughness'].default_value = coat_rough
    b.inputs['Transmission Weight'].default_value = transmission
    b.inputs['IOR'].default_value = ior
    if emission:
        b.inputs['Emission Color'].default_value = (*emission, 1)
        b.inputs['Emission Strength'].default_value = estrength
    return m


def build_materials():
    M = {}
    M['paint'] = mat_principled('Paint_Satin_Black', (0.006, 0.006, 0.007), rough=0.38, coat=0.35, coat_rough=0.32)
    M['bumper'] = mat_principled('Paint_Satin_Black_Bumper', (0.006, 0.006, 0.007), rough=0.38, coat=0.35, coat_rough=0.32)
    M['glass'] = mat_principled('Glass_Tinted', (0.004, 0.005, 0.006), rough=0.03, coat=0.0)
    M['lens'] = mat_principled('Lamp_Lens_Clear', (1, 1, 1), rough=0.0, transmission=1.0, ior=1.49)
    M['chrome'] = mat_principled('Lamp_Chrome', (0.85, 0.86, 0.88), rough=0.08, metal=1.0)
    M['amber'] = mat_principled('Lamp_Amber', (0.9, 0.35, 0.02), rough=0.25, emission=(1.0, 0.35, 0.0), estrength=0.6)
    M['led'] = mat_principled('LED_White', (1, 1, 1), rough=0.3, emission=(0.85, 0.92, 1.0), estrength=12.0)
    M['tail'] = mat_principled('Tail_Lamp_Red', (0.35, 0.0, 0.01), rough=0.05, coat=1.0, emission=(1, 0, 0), estrength=0.3)
    M['trim_gloss'] = mat_principled('Trim_Gloss_Black', (0.008, 0.008, 0.009), rough=0.08, coat=1.0)
    M['plastic'] = mat_principled('Plastic_Textured_Black', (0.018, 0.018, 0.019), rough=0.75)
    M['well'] = mat_principled('Wheel_Well_Liner', (0.01, 0.01, 0.01), rough=0.9)
    M['rubber'] = mat_principled('Tyre_Rubber', (0.022, 0.022, 0.023), rough=0.88)
    M['rim'] = mat_principled('Rim_Satin_Black', (0.018, 0.019, 0.021), rough=0.35, metal=0.7, coat=0.3, coat_rough=0.25)
    M['brake'] = mat_principled('Brake_Disc', (0.35, 0.35, 0.36), rough=0.35, metal=1.0)
    M['ground'] = mat_principled('Ground_Concrete', (0.16, 0.16, 0.155), rough=0.85)
    M['wire'] = mat_principled('Wire_Emit', (1, 1, 1), emission=(0.55, 0.85, 1.0), estrength=3.0)
    M['shade'] = mat_principled('Wire_Base', (0.05, 0.055, 0.06), rough=0.6)
    M['cutter'] = mat_principled('Cutter_Helper', (1, 0.2, 0.2), rough=0.5)
    M['emblem'] = mat_principled('Emblem_Black_Chrome', (0.03, 0.03, 0.035), rough=0.12, metal=1.0)
    M['smoke'] = mat_principled('Lamp_Smoked', (0.02, 0.02, 0.022), rough=0.1, metal=0.6)
    M['lens_dark'] = mat_principled('Lamp_Projector_Lens', (0.05, 0.05, 0.06), rough=0.0, coat=1.0)
    M['emblem_blue'] = mat_principled('Emblem_Cover_Gloss_Black', (0.004, 0.004, 0.005), rough=0.03, coat=1.0)
    # honeycomb grille: brick texture -> bump + darkening
    g = mat_principled('Grille_Honeycomb', (0.02, 0.02, 0.021), rough=0.55)
    nt = g.node_tree; b = nt.nodes['Principled BSDF']
    tc = nt.nodes.new('ShaderNodeTexCoord')
    br = nt.nodes.new('ShaderNodeTexBrick')
    br.offset = 0.5; br.inputs['Scale'].default_value = 1.0
    br.inputs['Brick Width'].default_value = 0.028; br.inputs['Row Height'].default_value = 0.014
    br.inputs['Mortar Size'].default_value = 0.0035
    br.inputs['Color1'].default_value = (0.0, 0.0, 0.0, 1); br.inputs['Color2'].default_value = (0.0, 0.0, 0.0, 1)
    br.inputs['Mortar'].default_value = (1, 1, 1, 1)
    nt.links.new(tc.outputs['Object'], br.inputs['Vector'])
    bump = nt.nodes.new('ShaderNodeBump'); bump.inputs['Strength'].default_value = 1.0
    bump.inputs['Distance'].default_value = 0.004
    nt.links.new(br.outputs['Fac'], bump.inputs['Height'])
    nt.links.new(bump.outputs['Normal'], b.inputs['Normal'])
    mix = nt.nodes.new('ShaderNodeMix'); mix.data_type = 'RGBA'
    mix.inputs['A'].default_value = (0.001, 0.001, 0.001, 1); mix.inputs['B'].default_value = (0.03, 0.03, 0.032, 1)
    nt.links.new(br.outputs['Fac'], mix.inputs['Factor'])
    nt.links.new(mix.outputs['Result'], b.inputs['Base Color'])
    M['grille'] = g
    # ground: noise variation
    nt = M['ground'].node_tree; b = nt.nodes['Principled BSDF']
    nz = nt.nodes.new('ShaderNodeTexNoise'); nz.inputs['Scale'].default_value = 1.5
    cr = nt.nodes.new('ShaderNodeValToRGB')
    cr.color_ramp.elements[0].color = (0.035, 0.035, 0.034, 1); cr.color_ramp.elements[1].color = (0.10, 0.10, 0.098, 1)
    nt.links.new(nz.outputs['Fac'], cr.inputs['Fac']); nt.links.new(cr.outputs['Color'], b.inputs['Base Color'])
    for k in ('paint', 'bumper'):
        M[k].node_tree.nodes['Principled BSDF'].inputs['Specular IOR Level'].default_value = 0.35
    M['glass'].node_tree.nodes['Principled BSDF'].inputs['Specular IOR Level'].default_value = 0.45
    return M


# --------------------------------------------------------------------------
# BODY SURFACE
# --------------------------------------------------------------------------
def build_body_raw():
    bm = bmesh.new()
    vrows = []
    for L in L_samples():
        hs = half_section(L)
        ring = hs + [(-x, z) for x, z in reversed(hs[1:-1])]
        Y = L2Y(L)
        vrows.append([bm.verts.new((x, Y, z)) for x, z in ring])
    n = len(vrows[0])
    for i in range(len(vrows) - 1):
        a, b = vrows[i], vrows[i + 1]
        for j in range(n):
            k = (j + 1) % n
            try:
                bm.faces.new((a[j], a[k], b[k], b[j]))
            except ValueError:
                pass
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    bmesh.ops.dissolve_degenerate(bm, edges=bm.edges, dist=1e-6)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return bm


def wheel_arch_cutter(M):
    bm = bmesh.new()
    for A in (ARCH_F, ARCH_R):
        r = A['r'] + P['arch_extra_r']
        for s in (-1, 1):
            x0 = s * P['arch_inner_x']; x1 = s * 1.4
            mat = Matrix.Translation(((x0 + x1) / 2, L2Y(A['L']), A['zc'])) @ Matrix.Rotation(math.pi / 2, 4, 'Y')
            bmesh.ops.create_cone(bm, cap_ends=True, segments=96, radius1=r, radius2=r,
                                  depth=abs(x1 - x0), matrix=mat)
    me = mesh_from_bm(bm, 'ArchCutter'); me.materials.append(M['well'])
    return me


# --------------------------------------------------------------------------
# PART CLASSIFICATION (projection onto blueprint / photo label maps)
# --------------------------------------------------------------------------
SIDE_PART = {
    'win_front': 'Glass_Side', 'win_rear': 'Glass_Side', 'win_quarter': 'Glass_Side', 'a_pillar': 'Glass_Side',
    'b_pillar': 'Trim_Pillar', 'mirror': 'Door_Front', 'door_front': 'Door_Front', 'door_rear': 'Door_Rear',
    'bumper_front': 'Front_Bumper', 'quarter': 'Body', 'tail': 'Tail_Light', 'headlight': 'Headlight',
    'roof': 'Body', 'fender': 'Fender', 'sill': 'Body', 'rear_bumper': 'Rear_Bumper',
    'rear_bumper_low': 'Rear_Bumper', 'rear_bumper_up': 'Rear_Bumper',
}
WINDSHIELD_TOP_L = 2.02
REAR_GLASS = (3.28, 4.18)
COWL_L = 1.13


def classify(c, n, is_well):
    x, Y, z = c; L = Y + FA; ax = abs(x); side = 'L' if x >= 0 else 'R'
    nx, ny, nz = n
    if is_well:
        return 'Wheel_Liners'
    sided = lambda p: p + '_' + side if p in ('Glass_Side', 'Trim_Pillar', 'Door_Front', 'Door_Rear',
                                             'Fender', 'Headlight', 'Tail_Light') else p
    # ---- headlight: union of photo (front-ish faces) and blueprint (side-ish faces) ----
    if L < 0.9 and nz < 0.92:
        if (ny < 0.1 and front_label(x, L, z) == 'headlight') or \
           (abs(nx) > 0.12 and side_label(L, z) == 'headlight'):
            return 'Headlight_' + side
    # ---- front-facing: front photo ----
    if L < 1.0 and ny < -0.35 and abs(nx) < 0.75:
        fl = front_label(x, L, z)
        if fl == 'headlight':
            return 'Headlight_' + side
        if fl in ('grille_upper', 'grille_lower', 'fog'):
            return 'Front_Bumper'
        ah = above_hood_edge(x, L, z)
        if ah is True:
            return 'Hood'
        if ah is False:
            return 'Front_Bumper'
        # beside/below headlight (outside hood-edge span): use blueprint label
        sl = side_label(L, z)
        if sl in ('headlight', 'fender'):
            return sided(SIDE_PART[sl])
        if z > ZBELT(L) - 0.02 and nz > 0.3:
            return 'Hood'
        return 'Front_Bumper'
    # ---- side-facing: blueprint ----
    if abs(nx) >= 0.45:
        sl = side_label(L, z)
        if sl in SIDE_PART:
            return sided(SIDE_PART[sl])
        # outside silhouette regions (e.g. arch lips, roof edge)
        if L < FA - ARCH_F['r']:
            return 'Front_Bumper' if z < ZBELT(L) - 0.08 else 'Fender_' + side
        if L < FA + 0.5:
            return 'Fender_' + side if z > 0.35 else 'Body'
        return 'Body'
    # ---- rear-facing ----
    if ny > 0.35 and L > 3.9:
        if z < 0.60:
            return 'Rear_Bumper'
        if ax > 0.42 and z < 1.02:
            return 'Tail_Light_' + side
        if 0.84 < z < 1.0 and ax < 0.42:
            return 'Glass_Rear_Lower'
        return 'Hatch'
    # ---- top-facing ----
    if nz > 0.3:
        if L < COWL_L:
            return 'Hood'
        edge = half_w(L, z) - 0.07
        if L < WINDSHIELD_TOP_L:
            return 'Glass_Windshield' if (L > COWL_L + 0.03 and ax < edge) else 'Body'
        if REAR_GLASS[0] < L < REAR_GLASS[1] and ax < edge:
            return 'Glass_Rear'
        if L >= REAR_GLASS[1]:
            return 'Hatch'
        return 'Body'
    if nz < -0.3:
        if L < 0.45:
            return 'Front_Bumper'
        if L > LEN - 0.45:
            return 'Rear_Bumper'
    return 'Body'


def clean_labels(bm, flab, iters=3):
    for _ in range(iters):
        changed = 0
        for f in bm.faces:
            nb = [flab[g.index] for e in f.edges for g in e.link_faces if g is not f]
            if not nb:
                continue
            if nb.count(flab[f.index]) < 2:
                best = max(set(nb), key=nb.count)
                if best != flab[f.index] and not best.startswith('Wheel') and not flab[f.index].startswith('Wheel'):
                    flab[f.index] = best; changed += 1
        if not changed:
            break


def merge_islands(bm, flab, min_faces=60):
    """Reassign small connected fragments of a label to the surrounding label."""
    for _ in range(3):
        seen = [False] * len(flab); changed = 0
        for f0 in bm.faces:
            if seen[f0.index]:
                continue
            lab = flab[f0.index]; comp = [f0]; seen[f0.index] = True; k = 0
            while k < len(comp):
                f = comp[k]; k += 1
                for e in f.edges:
                    for g in e.link_faces:
                        if not seen[g.index] and flab[g.index] == lab:
                            seen[g.index] = True; comp.append(g)
            if len(comp) < min_faces and not lab.startswith('Wheel'):
                cs = set(f.index for f in comp)
                nb = [flab[g.index] for f in comp for e in f.edges for g in e.link_faces if g.index not in cs]
                if nb:
                    best = max(set(nb), key=nb.count)
                    for f in comp:
                        flab[f.index] = best
                    changed += 1
        if not changed:
            break


def smooth_seams(bm, flab, iters=14):
    bvh = BVHTree.FromBMesh(bm)
    seam_e = [e for e in bm.edges if len(e.link_faces) == 2 and
              flab[e.link_faces[0].index] != flab[e.link_faces[1].index]]
    nbr = {}
    for e in seam_e:
        a, b = e.verts
        nbr.setdefault(a, []).append(b); nbr.setdefault(b, []).append(a)
    movable = [v for v, nn in nbr.items() if len(nn) == 2 and
               len({flab[f.index] for f in v.link_faces}) == 2 and not v.is_boundary]
    for _ in range(iters):
        new = {}
        for v in movable:
            a, b = nbr[v]
            new[v] = v.co * 0.5 + (a.co + b.co) * 0.25
        for v, co in new.items():
            hit = bvh.find_nearest(co)
            v.co = hit[0] if hit[0] is not None else co


PART_MAT = {
    'Glass': 'glass', 'Trim_Pillar': 'trim_gloss', 'Headlight': 'lens', 'Tail_Light': 'tail',
    'Wheel_Liners': 'well', 'Front_Bumper': 'bumper',
}


def part_material(name, M):
    for k, v in PART_MAT.items():
        if name.startswith(k):
            return M[v]
    return M['paint']


# --------------------------------------------------------------------------
# WHEELS
# --------------------------------------------------------------------------
def lathe(profile, segs, name):
    """profile: list of (r, a) ; axis = X (local). returns bmesh"""
    bm = bmesh.new()
    rows = []
    for i in range(segs):
        t = 2 * math.pi * i / segs
        rows.append([bm.verts.new((a, r * math.cos(t), r * math.sin(t))) for r, a in profile])
    for i in range(segs):
        A, B = rows[i], rows[(i + 1) % segs]
        for j in range(len(profile) - 1):
            bm.faces.new((A[j], A[j + 1], B[j + 1], B[j]))
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    return bm


def build_wheel(name, loc, outward, M, C):
    R = P['tyre_radius']; W = P['tyre_width']; rr = P['rim_in'] * 0.0254 / 2
    root = bpy.data.objects.new(name, None); C.objects.link(root)
    root.location = loc
    root.rotation_euler = (0, 0, 0 if outward > 0 else math.pi)
    # tyre carcass (outward = +local X)
    h = W / 2
    prof = [(rr + 0.005, -h + 0.012), (rr + 0.02, -h), (R - 0.06, -h - 0.006), (R - 0.022, -h + 0.004),
            (R - 0.006, -h + 0.03), (R - 0.006, h - 0.03), (R - 0.022, h - 0.004), (R - 0.06, h + 0.006),
            (rr + 0.02, h), (rr + 0.005, h - 0.012)]
    bm = lathe(prof, 128, name)
    # A/T tread blocks
    pitches = 56
    for i in range(pitches):
        t0 = 2 * math.pi * i / pitches
        for k, (a0, a1) in enumerate(((-h + 0.012, -0.058), (-0.050, -0.004), (0.004, 0.050), (0.058, h - 0.012))):
            off = (0.35 if (k + i) % 2 else 0.0) * (2 * math.pi / pitches)
            ta, tb = t0 + off, t0 + off + 0.62 * 2 * math.pi / pitches
            r0, r1 = R - 0.012, R + 0.0
            vs = []
            for (a, r) in ((a0, r0), (a1, r0), (a1, r1), (a0, r1)):
                for tt in (ta, tb):
                    vs.append((a, r * math.cos(tt), r * math.sin(tt)))
            geo = bmesh.ops.create_cube(bm, size=1.0)
            cv = geo['verts']
            # map cube verts (-.5..+.5) -> block
            for v in cv:
                a = a0 if v.co.x < 0 else a1
                r = r0 if v.co.z < 0 else r1
                tt = ta if v.co.y < 0 else tb
                if abs(a) > h - 0.03:
                    r -= 0.004
                v.co = (a, r * math.cos(tt), r * math.sin(tt))
    me = mesh_from_bm(bm, name + '_Tyre'); me.materials.append(M['rubber'])
    ob = new_obj(name + '_Tyre', me, C, root); shade_smooth(ob, 40)
    # rim barrel + face
    rp = [(rr - 0.01, -h + 0.02), (rr + 0.012, -h + 0.02), (rr + 0.012, -h + 0.03), (rr - 0.005, -h + 0.035),
          (rr - 0.02, 0.0), (rr - 0.005, h - 0.04), (rr + 0.012, h - 0.028), (rr + 0.014, h - 0.014),
          (rr - 0.004, h - 0.008), (rr - 0.018, h - 0.02)]
    bm = lathe(rp, 96, name)
    # hub
    hp = [(0.0, h - 0.035), (0.035, h - 0.034), (0.05, h - 0.03), (0.075, h - 0.045), (0.075, h - 0.075), (0.0, h - 0.075)]
    hb = lathe(hp, 48, name); _merge(bm, hb)
    # 10 split spokes (multi-spoke look)
    nsp = 10
    for i in range(nsp):
        for dv in (-1, 1):
            t = 2 * math.pi * i / nsp + dv * 0.075
            geo = bmesh.ops.create_cube(bm, size=1.0)
            for v in geo['verts']:
                rad = 0.06 if v.co.x < 0 else rr - 0.012
                ang = t + (v.co.y * (0.16 if v.co.x < 0 else 0.075)) + dv * (0.035 if v.co.x > 0 else 0.0)
                depth = (h - 0.042) - 0.030 * (rad - 0.06) / (rr - 0.07) + v.co.z * 0.034
                v.co = (depth, rad * math.cos(ang), rad * math.sin(ang))
    me = mesh_from_bm(bm, name + '_Rim'); me.materials.append(M['rim'])
    ob = new_obj(name + '_Rim', me, C, root); shade_smooth(ob, 30)
    # brake disc
    bm = lathe([(0.08, -0.02), (0.14, -0.012), (0.142, 0.012), (0.08, 0.012)], 64, name)
    me = mesh_from_bm(bm, name + '_Brake'); me.materials.append(M['brake'])
    new_obj(name + '_Brake', me, C, root)
    return root


def _merge(bm, other):
    m = bpy.data.meshes.new('_tmp'); other.to_mesh(m); bm.from_mesh(m); bpy.data.meshes.remove(m)


# --------------------------------------------------------------------------
# FRONT BUMPER DETAILING
# --------------------------------------------------------------------------
def prism(poly_xz, y0, y1, name, mirror=False):
    bm = bmesh.new()
    polys = [poly_xz] + ([[(-x, z) for x, z in poly_xz][::-1]] if mirror else [])
    for pg in polys:
        a = [bm.verts.new((x, y0, z)) for x, z in pg]
        b = [bm.verts.new((x, y1, z)) for x, z in pg]
        n = len(pg)
        bm.faces.new(a[::-1]); bm.faces.new(b)
        for i in range(n):
            j = (i + 1) % n
            bm.faces.new((a[i], a[j], b[j], b[i]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return bm


def surface_y(bvh, x, z):
    hit = bvh.ray_cast(Vector((x, -3.0, z)), Vector((0, 1, 0)))
    return hit


# --------------------------------------------------------------------------
# FRONT BUMPER DETAILING (openings back-projected from the front photo)
# --------------------------------------------------------------------------
def photo_poly_to_xz(bvh, pix, mirror_full=False):
    """Back-project photo polygon (left half = vehicle right) onto the bumper surface.
    Returns list of (X, z) and max surface Y over the hits."""
    cx = CAM['cx']
    if mirror_full:
        # rotate so the half-outline runs from the centre line outward and back to it
        isc = [abs(p[0] - cx) < 0.5 for p in pix]
        last = max(i for i, c in enumerate(isc) if c)
        path = [p for p in (pix[last + 1:] + pix[:last + 1]) if abs(p[0] - cx) >= 0.5]
        pix = path + [(2 * cx - u, v) for u, v in reversed(path)]
    out = []; ys = []
    for u, v in pix:
        o, d = front_ray(u, v)
        hit = bvh.ray_cast(o, d, 12.0)
        if hit[0] is None:
            continue
        out.append((hit[0].x, hit[0].z)); ys.append(hit[0].y)
    return out, (max(ys) if ys else None)


def build_front_bumper(bumper, body_volume, M, C, CC):
    dg = bpy.context.evaluated_depsgraph_get()
    bvh = BVHTree.FromObject(bumper, dg)
    polys = json.load(open(os.path.join(REF, 'front_polys.json')))
    items = []
    for name, key, full, depth in (('LowerGrille', 'grille_lower', True, 1.0), ('UpperGrille', 'grille_upper', True, 0.6),
                                   ('Fog_Housing_R', 'fog', False, 0.7)):
        pts, ymax = photo_poly_to_xz(bvh, polys[key], full)
        if len(pts) < 3:
            print('WARN: opening', name, 'did not project'); continue
        items.append(('FB_Cutter_' + name, pts, ymax + P['opening_depth'] * depth))
        if name.endswith('_R'):
            items.append(('FB_Cutter_' + name[:-2] + '_L', [(-x, z) for x, z in pts][::-1], ymax + P['opening_depth'] * depth))
    cutters = []
    for name, poly, yb in items:
        bm = prism(poly, -2.0, yb - 0.004, name)
        me = mesh_from_bm(bm, name); me.materials.append(M['cutter'])
        ob = new_obj(name, me, CC, bumper.parent)
        ob.display_type = 'WIRE'; ob.hide_render = True
        ob['back_plane_Y'] = yb
        cutters.append((ob, poly, yb))
    sm = bumper.modifiers.new('Shell_Thickness', 'SOLIDIFY')
    sm.thickness = P['bumper_shell_t']; sm.offset = -1.0; sm.use_rim = True; sm.use_even_offset = True
    bmod = bumper.modifiers.new('Openings', 'BOOLEAN')
    bmod.operation = 'DIFFERENCE'; bmod.solver = 'EXACT'
    bmod.operand_type = 'COLLECTION'; bmod.collection = CC
    # return flanges
    fl_bm = bmesh.new()
    for ob, poly, yb in cutters:
        bm = bmesh.new(); n = len(poly)
        a = [bm.verts.new((x, -2.0, z)) for x, z in poly]
        b = [bm.verts.new((x, yb, z)) for x, z in poly]
        for i in range(n):
            j = (i + 1) % n
            bm.faces.new((a[i], a[j], b[j], b[i]))
        me = mesh_from_bm(bm, '_tube'); tube = new_obj('_tube', me, C, bumper.parent)
        sd = tube.modifiers.new('s', 'SOLIDIFY'); sd.thickness = P['flange_t']; sd.offset = 0.0
        bo = tube.modifiers.new('b', 'BOOLEAN'); bo.operation = 'INTERSECT'; bo.solver = 'EXACT'; bo.object = body_volume
        apply_mods(tube)
        _merge(fl_bm, _bm_from(tube))
        bpy.data.objects.remove(tube); bpy.data.meshes.remove(me)
    me = mesh_from_bm(fl_bm, 'Front_Bumper_Flanges'); me.materials.append(M['plastic'])
    new_obj('Front_Bumper_Flanges', me, C, bumper.parent)

    def flat_insert(name, poly, yb, mat, grow=0.01):
        cx = sum(p[0] for p in poly) / len(poly); cz = sum(p[1] for p in poly) / len(poly)
        bm = bmesh.new()
        vs = []
        for x, z in poly:
            d = Vector((x - cx, z - cz)); d = d.normalized() * (d.length + grow)
            vs.append(bm.verts.new((cx + d.x, yb, cz + d.y)))
        try:
            bm.faces.new(vs)
        except ValueError:
            pass
        me = mesh_from_bm(bm, name); me.materials.append(mat)
        return new_obj(name, me, C, bumper.parent)
    for ob, poly, yb in cutters:
        nm = ob.name.replace('FB_Cutter_', '')
        if 'Grille' in nm:
            flat_insert('Front_Bumper_' + nm + '_Insert', poly, yb - 0.002, M['plastic'])
            lattice_grille('Front_Bumper_' + nm + '_Mesh', poly, yb, M, C, bumper.parent,
                           pitch=0.03 if 'Upper' in nm else 0.042)
        else:
            flat_insert('Front_Bumper_' + nm + '_Back', poly, yb - 0.002, M['trim_gloss'])
            # fog/clearance lamp: lens + 3 LED dots (pre-facelift)
            xs = [p[0] for p in poly]; zs = [p[1] for p in poly]
            xc = sum(xs) / len(xs); zlo, zhi = min(zs), max(zs)
            bm = bmesh.new()
            for k in range(3):
                zz = zlo + (zhi - zlo) * (0.61 - 0.095 * k)       # 3 LED dots (photo)
                bmesh.ops.create_uvsphere(bm, u_segments=16, v_segments=8, radius=0.011,
                                          matrix=Matrix.Translation((xc, yb - 0.012, zz)))
            bmesh.ops.create_uvsphere(bm, u_segments=20, v_segments=10, radius=0.022,
                                      matrix=Matrix.Translation((xc, yb - 0.015, zlo + (zhi - zlo) * 0.78)))
            me = mesh_from_bm(bm, 'Front_Bumper_' + nm + '_LEDs'); me.materials.append(M['led'])
            new_obj(me.name, me, C, bumper.parent)
    # emblem
    em = RD['emblem']
    o, d = front_ray(em['cx'], em['cy'])
    hit = bvh.ray_cast(o, d, 12.0)
    if hit[0] is not None:
        loc, nrm = hit[0], hit[1]
        bm = bmesh.new()
        W, H = P['emblem_w'], P['emblem_h']
        ring_bm_ellipse(bm, W / 2, H / 2, 0.010, 0.0)
        ring_bm_ellipse(bm, W * 0.34, H * 0.20, 0.008, H * 0.18)
        ring_bm_ellipse(bm, W * 0.16, H * 0.43, 0.008, -H * 0.05)
        rot = Vector((0, -1, 0)).rotation_difference(nrm).to_matrix().to_4x4()
        bmesh.ops.transform(bm, matrix=Matrix.Translation(loc + nrm * 0.004) @ rot, verts=bm.verts)
        me = mesh_from_bm(bm, 'Front_Bumper_Emblem'); me.materials.append(M['emblem'])
        e = new_obj('Front_Bumper_Emblem', me, C, bumper.parent); shade_smooth(e, 60)
        # emblem backing disc (radar cover position on the real car)
        bm = bmesh.new()
        bmesh.ops.create_circle(bm, cap_ends=True, segments=48, radius=1.0)
        for v in bm.verts:
            v.co = (v.co.x * W * 0.49, 0.0, v.co.y * H * 0.49)
        bmesh.ops.transform(bm, matrix=Matrix.Translation(loc + nrm * 0.002) @ rot, verts=bm.verts)
        me = mesh_from_bm(bm, 'Front_Bumper_Emblem_Cover'); me.materials.append(M['emblem_blue'])
        new_obj(me.name, me, C, bumper.parent)
    return cutters


def lattice_grille(name, poly, yb, M, C, parent, pitch=0.042, bar=0.0055, depth=0.016):
    """Diamond lattice (two sets of diagonal bars) clipped to the opening outline."""
    xs = [p[0] for p in poly]; zs = [p[1] for p in poly]
    x0, x1, z0, z1 = min(xs) - 0.05, max(xs) + 0.05, min(zs) - 0.05, max(zs) + 0.05
    span = (x1 - x0) + (z1 - z0)
    bm = bmesh.new()
    for sgn in (1, -1):
        k = -span
        while k < span:
            # bar along direction (1, sgn) in XZ, offset k along x
            a = Vector((x0 + k, 0, z0)); d = Vector((1, 0, sgn)).normalized()
            if sgn < 0:
                a = Vector((x0 + k, 0, z1))
            mid = a + d * (span * 0.75)
            rot = math.atan2(d.z, d.x)
            mat = (Matrix.Translation((mid.x, yb - depth / 2 - 0.004, mid.z)) @ Matrix.Rotation(-rot, 4, 'Y')
                   @ Matrix.Diagonal((span * 1.5, depth, bar, 1)))
            bmesh.ops.create_cube(bm, size=1.0, matrix=mat)
            k += pitch
    me = mesh_from_bm(bm, name); me.materials.append(M['plastic'])
    ob = new_obj(name, me, C, parent)
    cb = prism(poly, yb - 0.1, yb + 0.05, name + '_clip')
    cme = mesh_from_bm(cb, name + '_clip'); clip = new_obj(name + '_clip', cme, C, parent)
    bo = ob.modifiers.new('clip', 'BOOLEAN'); bo.operation = 'INTERSECT'; bo.solver = 'FAST'; bo.object = clip
    apply_mods(ob)
    bpy.data.objects.remove(clip); bpy.data.meshes.remove(cme)
    return ob


def ring_bm_ellipse(bm, a, b, t, cy, seg=72):
    """elliptical ring in XZ plane (facing -Y) with square-ish section t."""
    rows = []
    sec = [(-t / 2, 0.0), (t / 2, 0.0), (t / 2, -0.006), (-t / 2, -0.006)]
    for i in range(seg):
        th = 2 * math.pi * i / seg
        c, s = math.cos(th), math.sin(th)
        nrm = Vector((c / a, 0, s / b)).normalized()
        base = Vector((a * c, 0, cy + b * s))
        rows.append([bm.verts.new(base + nrm * dr + Vector((0, dy, 0))) for dr, dy in sec])
    for i in range(seg):
        A, B = rows[i], rows[(i + 1) % seg]
        for j in range(4):
            k = (j + 1) % 4
            bm.faces.new((A[j], A[k], B[k], B[j]))


def _bm_from(ob):
    bm = bmesh.new(); bm.from_mesh(ob.data)
    bmesh.ops.transform(bm, matrix=ob.matrix_basis, verts=bm.verts)
    return bm


# --------------------------------------------------------------------------
# LAMP INTERIORS / MIRRORS / HANDLES
# --------------------------------------------------------------------------
def lamp_interior(lamp_ob, M, C, kind):
    bm = bmesh.new(); bm.from_mesh(lamp_ob.data); bm.normal_update()
    for v in bm.verts:
        v.co -= v.normal * 0.020
    bmesh.ops.reverse_faces(bm, faces=bm.faces)
    me = mesh_from_bm(bm, lamp_ob.name + '_Housing')
    if kind == 'head':
        me.materials.append(M['chrome']); me.materials.append(M['smoke'])
        for p in me.polygons:
            c = p.center
            # lower "tail" of the pre-facelift lamp = smoked turn-signal section
            if c.z < 0.60 and abs(c.x) > 0.55:
                p.material_index = 1
    else:
        me.materials.append(M['tail'])
    ob = new_obj(me.name, me, C, lamp_ob.parent); shade_smooth(ob, 50)
    if kind == 'head':
        s = 1 if lamp_ob.name.endswith('L') else -1
        dg = bpy.context.evaluated_depsgraph_get()
        bvh = BVHTree.FromObject(lamp_ob, dg)
        bm = bmesh.new()
        u, v = 360, 470                      # projector centre in the front photo (vehicle right)
        o, d = front_ray(u if s < 0 else 2 * CAM['cx'] - u, v)
        hit = bvh.ray_cast(o, d, 12.0)
        if hit[0] is not None:
            bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=12, radius=0.030,
                                      matrix=Matrix.Translation(hit[0] + d * 0.035))
        me2 = mesh_from_bm(bm, lamp_ob.name + '_Projector'); me2.materials.append(M['lens_dark'])
        new_obj(me2.name, me2, C, lamp_ob.parent)
    return ob


def build_mirror(side, M, C, parent):
    s = 1 if side == 'L' else -1
    Lm, zm = 1.66, 1.035
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=1.0)
    for v in bm.verts:
        x, y, z = v.co
        if y > 0:
            y *= 0.35
        v.co = (x * 0.10, y * 0.075, z * 0.055)
    bmesh.ops.transform(bm, matrix=Matrix.Translation((s * 0.90, L2Y(Lm), zm)) @ Matrix.Rotation(s * -0.12, 4, 'Z'), verts=bm.verts)
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((s * 0.80, L2Y(Lm - 0.02), zm - 0.03)) @ Matrix.Diagonal((0.08, 0.07, 0.03, 1)))
    me = mesh_from_bm(bm, 'Mirror_' + side); me.materials.append(M['trim_gloss'])
    ob = new_obj(me.name, me, C, parent); shade_smooth(ob, 60)
    bm = bmesh.new()
    bmesh.ops.create_circle(bm, cap_ends=True, segments=32, radius=1.0)
    for v in bm.verts:
        v.co = (v.co.x * 0.088, 0, v.co.y * 0.045)
    bmesh.ops.transform(bm, matrix=Matrix.Translation((s * 0.90, L2Y(Lm) + 0.027, zm)), verts=bm.verts)
    me = mesh_from_bm(bm, 'Mirror_Glass_' + side); me.materials.append(M['chrome'])
    new_obj(me.name, me, C, parent)


def build_handles(M, C, parent, bvh):
    bm = bmesh.new()
    for s in (1, -1):
        for L, z in ((2.377, 0.841), (3.349, 0.904)):
            hit = bvh.ray_cast(Vector((s * 1.5, L2Y(L), z)), Vector((-s, 0, 0)))
            if hit[0] is None:
                continue
            geo = bmesh.ops.create_uvsphere(bm, u_segments=16, v_segments=8, radius=1.0)
            mat = Matrix.Translation(hit[0] + hit[1] * 0.006) @ Matrix.Diagonal((0.012, 0.085, 0.016, 1))
            bmesh.ops.transform(bm, matrix=mat, verts=geo['verts'])
    me = mesh_from_bm(bm, 'Door_Handles'); me.materials.append(M['paint'])
    ob = new_obj('Door_Handles', me, C, parent); shade_smooth(ob, 80)


# --------------------------------------------------------------------------
# SCENE
# --------------------------------------------------------------------------
def build(out_dir):
    global SIDE_LAB, FRONT_LAB
    bpy.ops.wm.read_factory_settings(use_empty=True)
    SIDE_LAB = _load_labels('side_labels.png'); FRONT_LAB = _load_labels('front_labels.png')
    sc = bpy.context.scene
    sc.unit_settings.system = 'METRIC'; sc.unit_settings.length_unit = 'MILLIMETERS'
    M = build_materials()
    C_car = coll('Prius_ZVW51')
    C_body = coll('Body', C_car)
    C_fb = coll('Front_Bumper', C_car)
    C_fbc = coll('Front_Bumper_Cutters', C_fb)
    C_lamps = coll('Lamps', C_car)
    C_glass = coll('Glass', C_car)
    C_wheels = coll('Wheels', C_car)
    C_ref = coll('Reference_Helpers', C_car)
    C_env = coll('Environment')

    root = bpy.data.objects.new('Body_Root', None); C_car.objects.link(root)
    root.empty_display_type = 'ARROWS'; root.empty_display_size = 0.5
    root.location = (0, 0, P['body_raise'])
    for k, v in P.items():
        if isinstance(v, (int, float)):
            root['p_' + k] = v

    bm = build_body_raw()
    me = mesh_from_bm(bm, 'Body_Volume'); me.materials.append(M['paint'])
    vol = new_obj('Body_Volume', me, C_ref, root)
    cut = new_obj('ArchCutter', wheel_arch_cutter(M), C_ref, root)
    bo = vol.modifiers.new('arches', 'BOOLEAN'); bo.operation = 'DIFFERENCE'; bo.solver = 'EXACT'
    bo.object = cut; bo.material_mode = 'TRANSFER'
    apply_mods(vol)
    bpy.data.objects.remove(cut)
    vol.hide_render = True; vol.hide_viewport = True

    bm = bmesh.new(); bm.from_mesh(vol.data); bm.normal_update(); bm.faces.ensure_lookup_table()
    well_idx = [i for i, m in enumerate(vol.data.materials) if m and m.name.startswith('Wheel_Well')]
    flab = [classify(f.calc_center_median(), f.normal, f.material_index in well_idx) for f in bm.faces]
    clean_labels(bm, flab)
    merge_islands(bm, flab)
    clean_labels(bm, flab)
    smooth_seams(bm, flab)
    labels = {}
    for i, lab in enumerate(flab):
        labels.setdefault(lab, []).append(i)
    parts = {}
    for lab, idxs in labels.items():
        b2 = bm.copy(); b2.faces.ensure_lookup_table()
        keep = set(idxs)
        bmesh.ops.delete(b2, geom=[f for f in b2.faces if f.index not in keep], context='FACES')
        if not lab.startswith('Wheel'):
            b2.normal_update()
            for v in [v for v in b2.verts if any(e.is_boundary for e in v.link_edges)]:
                v.co -= v.normal * 0.0025
        for f in b2.faces:
            f.material_index = 0
        me = mesh_from_bm(b2, lab); me.materials.append(part_material(lab, M))
        target = C_fb if lab == 'Front_Bumper' else C_glass if lab.startswith('Glass') else \
            C_lamps if ('Light' in lab) else C_body
        ob = new_obj(lab, me, target, root)
        shade_smooth(ob, 40)
        parts[lab] = ob
    print('PARTS:', sorted((k, len(v)) for k, v in labels.items()))

    bumper = parts['Front_Bumper']
    bumper['description'] = 'Front bumper fascia (approximate, visualisation grade). Independent object.'
    build_front_bumper(bumper, vol, M, C_fb, C_fbc)
    bpy.context.view_layer.layer_collection.children['Prius_ZVW51'].children['Front_Bumper'].children['Front_Bumper_Cutters'].hide_viewport = True

    for lab, ob in list(parts.items()):
        if lab.startswith('Headlight'):
            lamp_interior(ob, M, C_lamps, 'head')
        elif lab.startswith('Tail_Light'):
            lamp_interior(ob, M, C_lamps, 'tail')
    for s in ('L', 'R'):
        build_mirror(s, M, C_body, root)
    bmv = bmesh.new(); bmv.from_mesh(vol.data)
    build_handles(M, C_body, root, BVHTree.FromBMesh(bmv))

    R = P['tyre_radius']
    for name, A, tr, s in (('Wheel_FL', ARCH_F, P['track_front'], 1), ('Wheel_FR', ARCH_F, P['track_front'], -1),
                           ('Wheel_RL', ARCH_R, P['track_rear'], 1), ('Wheel_RR', ARCH_R, P['track_rear'], -1)):
        build_wheel(name, (s * (tr / 2 - P['tyre_width'] / 2 + 0.105), L2Y(A['L']), R), s, M, C_wheels)

    # environment
    bm = bmesh.new(); bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=40)
    me = mesh_from_bm(bm, 'Ground'); me.materials.append(M['ground']); new_obj('Ground', me, C_env)
    world = bpy.data.worlds.new('World'); sc.world = world; world.use_nodes = True
    nt = world.node_tree; bg = nt.nodes['Background']
    sky = nt.nodes.new('ShaderNodeTexSky'); sky.sky_type = 'NISHITA'
    sky.sun_elevation = math.radians(38); sky.sun_rotation = math.radians(150); sky.sun_size = math.radians(3)
    sky.air_density = 1.2; sky.dust_density = 2.0; sky.sun_intensity = 0.35
    nt.links.new(sky.outputs['Color'], bg.inputs['Color']); bg.inputs['Strength'].default_value = 0.16
    for name, loc, size, e, tgt in (('Softbox_Top', (0, 1.3, 6.0), (3.0, 7.0), 300, (0, 1.3, 0)),
                                    ('Softbox_Left', (6.0, 0.5, 2.6), (2.0, 5.0), 180, (0, 1.3, 0.7)),
                                    ('Softbox_Front', (-2.5, -6.5, 2.2), (3.0, 1.5), 120, (0, 0, 0.6))):
        ld = bpy.data.lights.new(name, 'AREA'); ld.shape = 'RECTANGLE'; ld.size, ld.size_y = size; ld.energy = e
        lo = bpy.data.objects.new(name, ld); C_env.objects.link(lo); lo.location = loc
        _aim(lo, Vector(tgt))

    cams = {
        'Cam_Front': ((0.0, -7.8, 0.95), (0, -0.1, 0.70), 70),
        'Cam_Front34': ((-4.4, -5.6, 1.35), (-0.15, 0.55, 0.62), 50),
        'Cam_Side': ((-9.5, 1.35, 0.95), (0, 1.35, 0.72), 60),
        'Cam_Rear34': ((4.8, 7.6, 1.6), (0, 1.6, 0.7), 50),
        'Cam_Bumper': ((-1.9, -2.7, 0.95), (0.0, -0.75, 0.45), 45),
        'Cam_Bumper_Front': ((0.0, -4.2, 0.55), (0.0, -0.8, 0.48), 50),
    }
    for n, (loc, tgt, lens) in cams.items():
        cd = bpy.data.cameras.new(n); cd.lens = lens
        co = bpy.data.objects.new(n, cd); C_env.objects.link(co); co.location = loc
        _aim(co, Vector(tgt))
    # reference-matching cameras (stock height, no lift) used for overlay checks
    cd = bpy.data.cameras.new('Cam_Ref_Side'); cd.type = 'ORTHO'
    cd.ortho_scale = 1613 * SM['scale']
    co = bpy.data.objects.new('Cam_Ref_Side', cd); C_env.objects.link(co)
    Lc = (SM['x_tip'] - 806.5) * SM['scale']; zc = (SM['y_ground'] - 280) * SM['scale']
    co.location = (-12.0, L2Y(Lc), zc); co.rotation_euler = (math.pi / 2, 0, -math.pi / 2)
    cd = bpy.data.cameras.new('Cam_Ref_Front'); cd.sensor_fit = 'HORIZONTAL'; cd.sensor_width = 36
    cd.lens = CAM['F'] / CAM['W'] * 36
    cd.shift_x = (CAM['W'] / 2 - CAM['cx']) / CAM['W']; cd.shift_y = (CAM['yc'] - CAM['H'] / 2) / CAM['W']
    co = bpy.data.objects.new('Cam_Ref_Front', cd); C_env.objects.link(co)
    co.location = (0.0, L2Y(-CAM['D']), CAM['hc']); co.rotation_euler = (math.pi / 2, 0, 0)
    sc.camera = bpy.data.objects['Cam_Front34']

    sc.render.engine = 'CYCLES'
    sc.cycles.samples = 64; sc.cycles.use_denoising = True
    sc.render.resolution_x, sc.render.resolution_y = 1600, 1000
    sc.view_settings.view_transform = 'AgX'; sc.view_settings.look = 'AgX - Medium High Contrast'
    sc.view_settings.exposure = -0.35
    try:
        txt = bpy.data.texts.new('generate_scene.py'); txt.write(open(__file__).read())
    except Exception:
        pass
    os.makedirs(out_dir, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out_dir, 'Prius_ZVW51.blend'), compress=True)
    return parts


def _aim(ob, target):
    d = target - ob.location
    ob.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()


def render_overlays(out_dir, quick=True):
    """Render the body from the two reference cameras (stock height, transparent bg)."""
    sc = bpy.context.scene
    rd = os.path.join(out_dir, 'renders', 'overlay'); os.makedirs(rd, exist_ok=True)
    root = bpy.data.objects['Body_Root']; z0 = root.location.z; root.location.z = 0.0
    hid = []
    for o in bpy.data.objects:
        if o.name == 'Ground' or o.name.startswith('Wheel_'):
            if not o.hide_render:
                o.hide_render = True; hid.append(o)
    for o in bpy.data.collections['Wheels'].all_objects:
        if not o.hide_render:
            o.hide_render = True; hid.append(o)
    sc.render.film_transparent = True
    old = (sc.render.resolution_x, sc.render.resolution_y, sc.cycles.samples, sc.render.resolution_percentage)
    sc.cycles.samples = 12; sc.render.resolution_percentage = 100
    for cam, (w, h), fn in (('Cam_Ref_Side', (1613, 560), 'side_raw.png'),
                            ('Cam_Ref_Front', (CAM['W'], CAM['H']), 'front_raw.png')):
        sc.render.resolution_x, sc.render.resolution_y = w, h
        sc.camera = bpy.data.objects[cam]; sc.render.filepath = os.path.join(rd, fn)
        bpy.ops.render.render(write_still=True)
    sc.render.resolution_x, sc.render.resolution_y, sc.cycles.samples, sc.render.resolution_percentage = old
    sc.render.film_transparent = False
    for o in hid:
        o.hide_render = False
    root.location.z = z0


# --------------------------------------------------------------------------
# EXPORT / TESTS / RENDER
# --------------------------------------------------------------------------
FB_EXPORT_OBJS = ['Front_Bumper', 'Front_Bumper_Flanges']


def export_bumper(out_dir):
    root = bpy.data.objects['Body_Root']; z0 = root.location.z
    root.location.z = 0.0
    bpy.context.view_layer.update()
    exp = os.path.join(out_dir, 'export'); os.makedirs(exp, exist_ok=True)
    for o in bpy.context.view_layer.objects:
        o.select_set(False)
    # full bumper assembly to OBJ (fascia, flanges, inserts, LED, emblem as separate o-groups)
    sel = [o for o in bpy.data.collections['Front_Bumper'].objects if o.type in ('MESH', 'CURVE')]
    for o in sel:
        o.select_set(True)
    bpy.context.view_layer.objects.active = sel[0]
    bpy.ops.wm.obj_export(filepath=os.path.join(exp, 'Front_Bumper.obj'), export_selected_objects=True,
                          apply_modifiers=True, global_scale=1000.0, forward_axis='Y', up_axis='Z',
                          export_materials=True, export_normals=True, export_uv=False)
    for o in sel:
        o.select_set(False)
    # structural shell only (fascia + flanges) joined to one mesh for STL
    dg = bpy.context.evaluated_depsgraph_get()
    bm = bmesh.new()
    for n in FB_EXPORT_OBJS:
        ob = bpy.data.objects[n]
        me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
        me.transform(ob.matrix_world)
        bm.from_mesh(me); bpy.data.meshes.remove(me)
    me = mesh_from_bm(bm, 'FB_STL'); tmp = bpy.data.objects.new('FB_STL', me)
    bpy.context.scene.collection.objects.link(tmp)
    tmp.select_set(True); bpy.context.view_layer.objects.active = tmp
    bpy.ops.wm.stl_export(filepath=os.path.join(exp, 'Front_Bumper.stl'), export_selected_objects=True,
                          global_scale=1000.0, forward_axis='Y', up_axis='Z', apply_modifiers=True)
    info = dict(verts=len(me.vertices), faces=len(me.polygons))
    bpy.data.objects.remove(tmp); bpy.data.meshes.remove(me)
    root.location.z = z0
    return info


def render_all(out_dir, quick=False):
    sc = bpy.context.scene
    rd = os.path.join(out_dir, 'renders'); os.makedirs(rd, exist_ok=True)
    if quick:
        sc.cycles.samples = 24; sc.render.resolution_percentage = 50
    shots = [('01_front.png', 'Cam_Front'), ('02_front_three_quarter.png', 'Cam_Front34'),
             ('03_side.png', 'Cam_Side'), ('04_rear_three_quarter.png', 'Cam_Rear34')]
    for fn, cam in shots:
        sc.camera = bpy.data.objects[cam]
        sc.render.filepath = os.path.join(rd, fn)
        bpy.ops.render.render(write_still=True)
    # ---- bumper only ----
    fb = bpy.data.collections['Front_Bumper']
    hidden = []
    for o in bpy.data.objects:
        if o.type in ('MESH', 'CURVE') and o.name not in fb.all_objects and o.name != 'Ground':
            if not o.hide_render:
                o.hide_render = True; hidden.append(o)
    for fn, cam in (('05_bumper_only.png', 'Cam_Bumper'), ('06_bumper_only_front.png', 'Cam_Bumper_Front')):
        sc.camera = bpy.data.objects[cam]; sc.render.filepath = os.path.join(rd, fn)
        bpy.ops.render.render(write_still=True)
    # ---- wireframe of bumper ----
    M_wire = bpy.data.materials['Wire_Emit']; M_base = bpy.data.materials['Wire_Base']
    tmp = []
    for o in list(fb.objects):
        if o.type != 'MESH' or o.hide_render:
            continue
        w = o.copy(); w.data = o.data.copy(); fb.objects.link(w)
        w.modifiers.clear()
        w.data.materials.clear(); w.data.materials.append(M_wire)
        wm = w.modifiers.new('wire', 'WIREFRAME'); wm.thickness = 0.0012; wm.use_replace = True
        tmp.append(w)
        o['_mats'] = [m.name for m in o.data.materials]
        for i in range(len(o.data.materials)):
            o.data.materials[i] = M_base
    sc.camera = bpy.data.objects['Cam_Bumper']; sc.render.filepath = os.path.join(rd, '07_bumper_wireframe.png')
    bpy.ops.render.render(write_still=True)
    for w in tmp:
        bpy.data.objects.remove(w)
    for o in fb.objects:
        if '_mats' in o:
            for i, n in enumerate(o['_mats']):
                o.data.materials[i] = bpy.data.materials[n]
            del o['_mats']
    # ---- car WITHOUT bumper (proves independence) ----
    for o in hidden:
        o.hide_render = False
    for o in fb.all_objects:
        o['_hr'] = o.hide_render; o.hide_render = True
    sc.camera = bpy.data.objects['Cam_Front34']; sc.render.filepath = os.path.join(rd, '08_car_without_bumper.png')
    bpy.ops.render.render(write_still=True)
    for o in fb.all_objects:
        o.hide_render = o['_hr']; del o['_hr']


if __name__ == '__main__':
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument('--render', action='store_true')
    ap.add_argument('--export', action='store_true')
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--overlay', action='store_true')
    a = ap.parse_args(argv)
    build(a.out)
    if a.export:
        print('STL:', export_bumper(a.out))
    if a.overlay:
        render_overlays(a.out)
    if a.render:
        render_all(a.out, a.quick)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(a.out, 'Prius_ZVW51.blend'), compress=True)
    print('DONE')
