"""
Toyota Prius XW50 (ZVW51) - procedural *approximate* visualisation scene
with an independent, replaceable FRONT BUMPER.

Run (headless):
    blender -b -P generate_scene.py -- --out <dir> [--render] [--export] [--quick]

IMPORTANT: this is NOT a CAD-accurate model of the car.  The body is generated
from published overall dimensions (length/width/height/wheelbase/track) and
hand-tuned profile curves.  See README.md for accuracy limits.

Vehicle coordinate system (VCS) used by every object and by the exports
    origin : ground plane, directly below the FRONT AXLE centre line,
             car at STOCK ride height on stock 195/65R15 tyres
    +X     : vehicle LEFT (US driver side)
    +Y     : REARWARD   (vehicle front points to -Y, Blender "front" view)
    +Z     : up
    units  : metres in the .blend (display mm), millimetres in OBJ/STL exports
The "Body_Root" empty lifts the body for the lift kit + bigger tyres; exports
temporarily zero it so bumper exports are always in stock VCS.
"""
import bpy, bmesh, math, sys, os, argparse
import numpy as np
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree

# --------------------------------------------------------------------------
# PARAMETERS
# --------------------------------------------------------------------------
P = dict(
    # published 2016-2018 Prius (US) dimensions, metres
    length=4.540, width=1.760, height=1.470, wheelbase=2.700,
    front_overhang=0.925, track_front=1.530, track_rear=1.540,
    stock_tyre_radius=0.3172,          # 195/65R15
    # owner's build
    lift=0.038,                        # planned suspension lift
    tyre_width=0.215, tyre_aspect=0.65, rim_in=16,   # 215/65R16 A/T (assumed)
    # wheel arches
    arch_r_front=0.372, arch_r_rear=0.362, arch_inner_x=0.47,
    # FRONT BUMPER (editable)
    bumper_rear_seam_L=0.615,          # bumper/fender seam, distance from front tip
    bumper_shell_t=0.003,              # shell thickness (Solidify)
    flange_t=0.0025,                   # opening return-flange thickness
    grille_top_z=0.425, grille_bot_z=0.215,
    grille_top_halfw=0.455, grille_bot_halfw=0.385,
    fang_poly=[(0.505, 0.285), (0.585, 0.285), (0.700, 0.520), (0.672, 0.590), (0.612, 0.560)],
    opening_depth=0.045,               # depth of grille/fang recess behind skin
    emblem_z=0.600, emblem_w=0.150, emblem_h=0.100,
)
P['tyre_radius'] = P['rim_in'] * 0.0254 / 2 + P['tyre_width'] * P['tyre_aspect']
P['body_raise'] = P['lift'] + (P['tyre_radius'] - P['stock_tyre_radius'])
FA = P['front_overhang']            # L of front axle (L = distance from front tip)
RA = FA + P['wheelbase']


def L2Y(L):
    return L - FA


# --------------------------------------------------------------------------
# PROFILE TABLES  (L = metres from front tip, stock height)
# --------------------------------------------------------------------------
def smooth_fn(table, sigma=0.03):
    Ls = np.array([t[0] for t in table]); Vs = np.array([t[1] for t in table])
    g = np.arange(-0.2, P['length'] + 0.2, 0.001)
    v = np.interp(g, Ls, Vs)
    k = int(sigma / 0.001)
    if k > 0:
        ker = np.exp(-0.5 * (np.arange(-3 * k, 3 * k + 1) / k) ** 2); ker /= ker.sum()
        v = np.convolve(np.pad(v, 3 * k, mode='edge'), ker, mode='valid')
    return lambda L: np.interp(L, g, v)


Z_TOP = smooth_fn([(0.0, 0.45), (0.04, 0.55), (0.10, 0.625), (0.18, 0.68), (0.28, 0.72),
                   (0.5, 0.77), (0.8, 0.83), (1.1, 0.90), (1.28, 0.965), (1.5, 1.085),
                   (1.8, 1.25), (2.1, 1.395), (2.3, 1.452), (2.45, 1.468), (2.7, 1.46),
                   (3.0, 1.415), (3.3, 1.335), (3.6, 1.225), (3.9, 1.125), (4.18, 1.065),
                   (4.26, 1.055), (4.31, 1.02), (4.42, 0.95), (4.49, 0.84), (4.53, 0.70),
                   (4.54, 0.62)], 0.02)
Z_BOT = smooth_fn([(0.0, 0.34), (0.02, 0.23), (0.05, 0.178), (0.2, 0.165), (0.6, 0.17),
                   (3.9, 0.18), (4.2, 0.24), (4.4, 0.29), (4.54, 0.36)], 0.02)
Z_BELT = smooth_fn([(0.0, 0.45), (0.1, 0.60), (0.25, 0.70), (0.5, 0.785), (0.9, 0.845),
                    (1.3, 0.94), (2.0, 0.985), (2.8, 1.025), (3.4, 1.05), (3.9, 1.055),
                    (4.25, 1.03), (4.40, 0.94), (4.54, 0.62)], 0.03)
Z_WMAX = smooth_fn([(0.0, 0.42), (0.3, 0.50), (0.9, 0.56), (3.5, 0.60), (4.54, 0.55)], 0.05)
W_MAX = smooth_fn([(0.0, 0.855), (0.5, 0.87), (1.2, 0.88), (3.2, 0.88), (4.0, 0.875),
                   (4.54, 0.84)], 0.05)
W_BELT = smooth_fn([(0.0, 0.70), (0.3, 0.765), (0.9, 0.80), (1.3, 0.815), (2.0, 0.81),
                    (3.0, 0.80), (3.8, 0.785), (4.3, 0.72), (4.54, 0.66)], 0.04)
W_TOP = smooth_fn([(0.0, 0.50), (1.0, 0.60), (1.28, 0.68), (1.6, 0.67), (2.3, 0.635),
                   (3.0, 0.625), (3.6, 0.61), (4.2, 0.58), (4.54, 0.55)], 0.05)


def zt(L): return float(Z_TOP(L))
def zb(L): return float(Z_BOT(L))
def zbelt(L): return float(min(Z_BELT(L), Z_TOP(L) - 0.015))


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def bez(P0, P1, P2, P3, n, start=True):
    out = []
    for i in range(n + 1):
        if i == 0 and not start:
            continue
        t = i / n; u = 1 - t
        out.append(tuple(u**3 * np.array(P0) + 3*u*u*t*np.array(P1) + 3*u*t*t*np.array(P2) + t**3*np.array(P3)))
    return out


def half_section(L):
    zb_, zt_, zbl = zb(L), zt(L), zbelt(L)
    wm, wbl, wt = float(W_MAX(L)), float(W_BELT(L)), float(W_TOP(L))
    zwm = float(np.clip(Z_WMAX(L), zb_ + 0.6 * (zbl - zb_) * 0.3, zb_ + 0.75 * (zbl - zb_)))
    wbot = wm - 0.05
    pts = []
    # A: flat floor
    for i in range(6):
        pts.append((wbot * i / 6, zb_))
    # B: lower round to max width
    pts += bez((wbot, zb_), (wbot + 0.9 * (wm - wbot), zb_), (wm, zb_ + 0.15 * (zwm - zb_)), (wm, zwm), 14)
    # C: max width to belt (shoulder)
    pts += bez((wm, zwm), (wm, zwm + 0.55 * (zbl - zwm)), (wbl + 0.35 * (wm - wbl), zbl - 0.08 * (zbl - zwm)),
               (wbl, zbl), 22, start=False)
    # D: belt -> centre top (greenhouse / hood)
    h = zt_ - zbl
    c = min(0.07, 0.45 * h)
    pts += bez((wbl, zbl), (min(wt, wbl - 0.02), zt_ - c), (wt * 0.55, zt_), (0.0, zt_), 44, start=False)
    return pts


def plan_factor_samples():
    """Return (L, f) samples. f scales X to round the nose / tail in plan view."""
    AF, PF, AR, PR = 0.50, 2.3, 0.30, 3.2
    out = []
    n = 110
    for i in range(n):
        th = (math.pi / 2) * i / n
        L = AF * (1 - math.cos(th) ** (2 / PF))
        out.append((L, math.sin(th) ** (2 / PF)))
    Lm = np.arange(AF, P['length'] - AR, 0.015)
    out += [(float(l), 1.0) for l in Lm]
    m = 80
    for i in range(m, -1, -1):
        th = (math.pi / 2) * i / m
        L = P['length'] - AR * (1 - math.cos(th) ** (2 / PR))
        out.append((L, math.sin(th) ** (2 / PR)))
    return out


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
    samples = plan_factor_samples()
    rings = []
    for L, f in samples:
        hs = half_section(L)
        ring = [(x * f, z) for x, z in hs]
        full = ring + [(-x, z) for x, z in reversed(ring[1:-1])]
        rings.append((L, full))
    bm = bmesh.new()
    vrows = []
    for L, ring in rings:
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
    for L, r in ((FA, P['arch_r_front']), (RA, P['arch_r_rear'])):
        for s in (-1, 1):
            x0 = s * P['arch_inner_x']; x1 = s * 1.4
            mat = Matrix.Translation(((x0 + x1) / 2, L2Y(L), P['stock_tyre_radius'])) @ Matrix.Rotation(math.pi / 2, 4, 'Y')
            bmesh.ops.create_cone(bm, cap_ends=True, segments=96, radius1=r, radius2=r,
                                  depth=abs(x1 - x0), matrix=mat)
    me = mesh_from_bm(bm, 'ArchCutter'); me.materials.append(M['well'])
    return me


# --------------------------------------------------------------------------
# PART CLASSIFICATION
# --------------------------------------------------------------------------
HL_U = [0.26, 0.30, 0.40, 0.60, 0.90, 1.15, 1.35, 1.50, 1.58]
HL_LO = [0.660, 0.630, 0.605, 0.595, 0.605, 0.640, 0.690, 0.745, 0.790]
HL_HI = [0.670, 0.695, 0.725, 0.748, 0.768, 0.782, 0.796, 0.802, 0.800]


def L_hood_front(ax):
    return 0.135 + 0.30 * (ax / 0.75) ** 2


SEAM_L = [0.615, 1.29, 1.33, 2.12, 2.40, 2.435, 2.45, 2.47, 3.08, 3.27, 3.32, 3.33, 4.10, 4.17]
SEAM_X = [0.735, -0.735, 0.45, -0.45, 0.26, -0.26]
SEAM_Z = [0.28, 0.62]


def bisect_seams(bm):
    for L in SEAM_L:
        geom = bm.verts[:] + bm.edges[:] + bm.faces[:]
        bmesh.ops.bisect_plane(bm, geom=geom, plane_co=(0, L2Y(L), 0), plane_no=(0, 1, 0), dist=1e-5)
    for x in SEAM_X:
        geom = bm.verts[:] + bm.edges[:] + bm.faces[:]
        bmesh.ops.bisect_plane(bm, geom=geom, plane_co=(x, 0, 0), plane_no=(1, 0, 0), dist=1e-5)
    for z in SEAM_Z:
        geom = bm.verts[:] + bm.edges[:] + bm.faces[:]
        bmesh.ops.bisect_plane(bm, geom=geom, plane_co=(0, 0, z), plane_no=(0, 0, 1), dist=1e-5)


def clean_labels(bm, flab, iters=3):
    """Remove isolated faces / spikes: a face whose label is shared by fewer than 2 of its
    edge-neighbours takes the majority label of those neighbours."""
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


def smooth_seams(bm, flab, iters=12):
    """Laplacian-smooth every seam polyline (edges between differently-labelled faces) so the
    stair-steps of face-wise classification become smooth curves; re-project onto the surface."""
    bvh = BVHTree.FromBMesh(bm)
    seam_e = [e for e in bm.edges if len(e.link_faces) == 2 and
              flab[e.link_faces[0].index] != flab[e.link_faces[1].index]]
    nbr = {}
    for e in seam_e:
        a, b = e.verts
        nbr.setdefault(a, []).append(b); nbr.setdefault(b, []).append(a)
    movable = [v for v, n in nbr.items() if len(n) == 2 and
               len({flab[f.index] for f in v.link_faces}) == 2 and not v.is_boundary]
    for _ in range(iters):
        new = {}
        for v in movable:
            a, b = nbr[v]
            new[v] = v.co * 0.5 + (a.co + b.co) * 0.25
        for v, co in new.items():
            hit = bvh.find_nearest(co)
            v.co = hit[0] if hit[0] is not None else co


def snap_curved_seams(bm, flab):
    """Move vertices lying on curved seams (headlight outline, hood front edge) onto the
    analytic seam curve, then re-project them onto the original surface."""
    bvh = BVHTree.FromBMesh(bm)
    moves = []
    for v in bm.verts:
        labs = {flab[f.index].rsplit('_', 1)[0] if flab[f.index][-2:] in ('_L', '_R') else flab[f.index]
                for f in v.link_faces}
        if len(labs) != 2:
            continue
        x, Y, z = v.co; ax = abs(x); L = Y + FA; u = ax + L
        tgt = None
        if 'Headlight' in labs:
            other = (labs - {'Headlight'}).pop()
            if other == 'Front_Bumper':
                tgt = Vector((x, Y, float(np.interp(u, HL_U, HL_LO))))
            elif other in ('Hood', 'Fender'):
                if ax > 0.735:
                    tgt = Vector((x, Y, float(np.interp(u, HL_U, HL_HI))))
                else:
                    tgt = Vector((x, L2Y(L_hood_front(ax) + 0.015), z))
        elif labs == {'Hood', 'Front_Bumper'}:
            tgt = Vector((x, L2Y(L_hood_front(ax) + (0.01 if ax < 0.26 else 0.0)), z))
        if tgt is not None and (tgt - v.co).length < 0.05:
            moves.append((v, tgt))
    for v, t in moves:
        co, nrm, idx, d = bvh.find_nearest(t)
        if co is not None:
            v.co = co


def classify(c, n, is_well):
    x, Y, z = c; L = Y + FA; ax = abs(x); side = 'L' if x >= 0 else 'R'
    nx, ny, nz = n
    if is_well:
        return 'Wheel_Liners'
    zbl = zbelt(L); ztop = zt(L)
    # ---- greenhouse glass / trim ----
    if 1.29 < L < 4.30 and z > zbl + 0.012:
        sidef = abs(nx) > 0.5
        if not sidef:
            if L < 2.12 and z > zbl + 0.02:
                return 'Glass_Windshield'
            if 3.08 < L < 4.17 and ax < 0.60:
                return 'Glass_Rear'
            if L >= 4.17:
                return 'Hatch'
            if L >= 2.12 and L <= 3.08:
                return 'Body'          # roof
        else:
            top_ok = z < ztop - 0.07
            front_ok = L > 1.40 + (z - 1.0) * 1.85
            rear_ok = L < 4.02 - (z - 1.05) * 1.3
            if top_ok and front_ok and rear_ok:
                if 2.40 < L < 2.47 or 3.27 < L < 3.32:
                    return 'Trim_Pillar_' + side
                return 'Glass_Side_' + side
    # ---- headlights ----
    u = ax + L
    if 0.26 < ax and L < 0.66 and (L < L_hood_front(ax) + 0.015 or ax > 0.735) and nz < 0.85:
        lo = np.interp(u, HL_U, HL_LO); hi = np.interp(u, HL_U, HL_HI)
        if HL_U[0] < u < HL_U[-1] and lo <= z <= hi:
            return 'Headlight_' + side
    # ---- hood ----
    if nz > 0.42 and L_hood_front(ax) < L < 1.29 and ax < 0.735:
        return 'Hood'
    # ---- front bumper ----
    if L < P['bumper_rear_seam_L']:
        if ax < 0.26 and L < L_hood_front(ax) + 0.01:
            return 'Front_Bumper'
        lo = np.interp(u, HL_U, HL_LO)
        if z < lo - 0.0 or nz < -0.5:
            return 'Front_Bumper'
        if ax < 0.735:
            return 'Hood'
        return 'Fender_' + side
    # ---- tail lamps ----
    if L > 4.10 and 0.70 < z < 1.02 and ax > 0.45 and (ny > 0.25 or abs(nx) > 0.4):
        if z > zbl - 0.10 or L > 4.30:
            return 'Tail_Light_' + side
    # ---- rear bumper ----
    if (L > 4.10 and z < 0.62) or (L > RA + P['arch_r_rear'] - 0.01 and z < 0.62):
        return 'Rear_Bumper'
    # ---- fenders ----
    if L < 1.33 and z > 0.28 and ax > 0.45 and nz < 0.9:
        return 'Fender_' + side
    # ---- doors ----
    if abs(nx) > 0.35 and z > 0.27:
        if 1.33 <= L < 2.435:
            return 'Door_Front_' + side
        if 2.45 <= L < RA - P['arch_r_rear'] - 0.005 or (2.45 <= L < 3.33 and z > 0.62):
            return 'Door_Rear_' + side
    # ---- hatch ----
    if L > 3.08 and z > 0.62 and ax < 0.64 and (abs(nx) < 0.55 or L > 4.17):
        return 'Hatch'
    return 'Body'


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


def grille_poly():
    t, b = P['grille_top_z'], P['grille_bot_z']
    tw, bw = P['grille_top_halfw'], P['grille_bot_halfw']
    return [(-bw + 0.03, b), (bw - 0.03, b), (bw, b + 0.03), (tw, t - 0.02), (tw - 0.02, t),
            (-tw + 0.02, t), (-tw, t - 0.02), (-bw, b + 0.03)]


def surface_y(bvh, x, z):
    hit = bvh.ray_cast(Vector((x, -3.0, z)), Vector((0, 1, 0)))
    return hit


def build_front_bumper(bumper, body_volume, M, C, CC):
    """Adds live modifiers (Solidify + Boolean cutters) and detail parts."""
    dg = bpy.context.evaluated_depsgraph_get()
    bvh = BVHTree.FromObject(bumper, dg)
    # ---- cutters ----
    cut_items = []
    gp = grille_poly()
    gy = max(surface_y(bvh, x, z)[0].y for x, z in gp if surface_y(bvh, x, z)[0]) + P['opening_depth']
    cut_items.append(('FB_Cutter_LowerGrille', gp, False, gy))
    fp = P['fang_poly']
    fy = max(surface_y(bvh, x, z)[0].y for x, z in fp if surface_y(bvh, x, z)[0]) + P['opening_depth'] * 0.7
    cut_items.append(('FB_Cutter_DRL_Housing_L', fp, False, fy))
    cut_items.append(('FB_Cutter_DRL_Housing_R', [(-x, z) for x, z in fp][::-1], False, fy))
    cutters = []
    for name, poly, mir, yb in cut_items:
        bm = prism(poly, -1.3, yb - 0.004, name)
        me = mesh_from_bm(bm, name); me.materials.append(M['cutter'])
        ob = new_obj(name, me, CC, bumper.parent)
        ob.display_type = 'WIRE'; ob.hide_render = True
        ob['back_plane_Y'] = yb
        cutters.append((ob, poly, yb))
    # ---- live modifiers on the fascia ----
    sm = bumper.modifiers.new('Shell_Thickness', 'SOLIDIFY')
    sm.thickness = P['bumper_shell_t']; sm.offset = -1.0; sm.use_rim = True; sm.use_even_offset = True
    bmod = bumper.modifiers.new('Openings', 'BOOLEAN')
    bmod.operation = 'DIFFERENCE'; bmod.solver = 'EXACT'
    bmod.operand_type = 'COLLECTION'; bmod.collection = CC
    # ---- return flanges: tube (polygon walls) ∩ body volume ----
    fl_bm = bmesh.new()
    for ob, poly, yb in cutters:
        bm = bmesh.new()
        n = len(poly)
        a = [bm.verts.new((x, -1.3, z)) for x, z in poly]
        b = [bm.verts.new((x, yb, z)) for x, z in poly]
        for i in range(n):
            j = (i + 1) % n
            bm.faces.new((a[i], a[j], b[j], b[i]))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        # make normals point outward from polygon centroid
        me = mesh_from_bm(bm, '_tube'); tube = new_obj('_tube', me, C, bumper.parent)
        sd = tube.modifiers.new('s', 'SOLIDIFY'); sd.thickness = P['flange_t']; sd.offset = 1.0
        bo = tube.modifiers.new('b', 'BOOLEAN'); bo.operation = 'INTERSECT'; bo.solver = 'EXACT'; bo.object = body_volume
        apply_mods(tube)
        _merge(fl_bm, _bm_from(tube))
        bpy.data.objects.remove(tube); bpy.data.meshes.remove(me)
    me = mesh_from_bm(fl_bm, 'Front_Bumper_Flanges'); me.materials.append(M['plastic'])
    flanges = new_obj('Front_Bumper_Flanges', me, C, bumper.parent)
    # ---- inserts ----
    def flat_insert(name, poly, yb, mat, grow=0.012):
        cx = sum(p[0] for p in poly) / len(poly); cz = sum(p[1] for p in poly) / len(poly)
        bm = bmesh.new()
        vs = [bm.verts.new((cx + (x - cx) * (1 + grow / 0.1), yb, cz + (z - cz) * (1 + grow / 0.1))) for x, z in poly]
        bm.faces.new(vs)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        for f in bm.faces:
            if f.normal.y > 0:
                f.normal_flip()
        me = mesh_from_bm(bm, name); me.materials.append(mat)
        return new_obj(name, me, C, bumper.parent)
    flat_insert('Front_Bumper_Grille_Insert', gp, gy - 0.002, M['plastic'])
    lattice_grille('Front_Bumper_Grille_Mesh', gp, gy, M, C, bumper.parent)
    flat_insert('Front_Bumper_DRL_Housing_L', fp, fy - 0.002, M['trim_gloss'])
    flat_insert('Front_Bumper_DRL_Housing_R', [(-x, z) for x, z in fp][::-1], fy - 0.002, M['trim_gloss'])
    # ---- LED DRL strips (3 segments, along outer edge of housing) ----
    p0, p1 = Vector((fp[1][0] - 0.012, 0, fp[1][1] + 0.02)), Vector((fp[2][0] - 0.016, 0, fp[2][1] - 0.01))
    for s in (1, -1):
        bm = bmesh.new()
        for k in range(3):
            a = p0.lerp(p1, k / 3 + 0.02); b = p0.lerp(p1, (k + 1) / 3 - 0.02)
            d = (b - a); length = d.length
            mat = (Matrix.Translation((s * (a.x + b.x) / 2, fy - 0.012, (a.z + b.z) / 2))
                   @ Matrix.Rotation(-s * math.atan2(d.x, d.z), 4, 'Y'))
            geo = bmesh.ops.create_cube(bm, size=1.0, matrix=mat @ Matrix.Diagonal((0.011, 0.01, length, 1)))
        me = mesh_from_bm(bm, 'Front_Bumper_DRL_LED_' + ('L' if s > 0 else 'R')); me.materials.append(M['led'])
        new_obj(me.name, me, C, bumper.parent)
    # ---- Toyota-style emblem (3 ellipses) ----
    hit = surface_y(bvh, 0.0, P['emblem_z'])
    loc, nrm = hit[0], hit[1]
    bm = bmesh.new()
    W, H = P['emblem_w'], P['emblem_h']
    for (a, b, t) in ((W / 2, H / 2, 0.009), (W * 0.34, H * 0.20, 0.008), (W * 0.16, H * 0.43, 0.008)):
        cy = 0.0 if a != W * 0.34 else H * 0.18
        if a == W * 0.16:
            cy = -H * 0.05
        ring_bm_ellipse(bm, a, b, t, cy)
    rot = Vector((0, -1, 0)).rotation_difference(nrm).to_matrix().to_4x4()
    bmesh.ops.transform(bm, matrix=Matrix.Translation(loc + nrm * 0.004) @ rot, verts=bm.verts)
    me = mesh_from_bm(bm, 'Front_Bumper_Emblem'); me.materials.append(M['chrome'])
    em = new_obj('Front_Bumper_Emblem', me, C, bumper.parent)
    shade_smooth(em, 60)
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
        v.co -= v.normal * 0.022
    bmesh.ops.reverse_faces(bm, faces=bm.faces)
    me = mesh_from_bm(bm, lamp_ob.name + '_Housing')
    if kind == 'head':
        me.materials.append(M['chrome']); me.materials.append(M['amber'])
        for p in me.polygons:
            c = p.center
            ax = abs(c.x); L = c.y + FA
            if 0.30 < ax < 0.44 and c.z < 0.635:
                p.material_index = 1
    else:
        me.materials.append(M['tail'])
    ob = new_obj(me.name, me, C, lamp_ob.parent); shade_smooth(ob, 50)
    if kind == 'head':
        # projector + LED strip along upper edge
        s = 1 if lamp_ob.name.endswith('L') else -1
        bm = bmesh.new()
        dg = bpy.context.evaluated_depsgraph_get()
        bvh = BVHTree.FromObject(lamp_ob, dg)
        for (ax, z, r) in ((0.60, 0.712, 0.032),):
            hit = bvh.ray_cast(Vector((s * ax, -3, z)), Vector((0, 1, 0)))
            if hit[0]:
                bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=12, radius=r,
                                          matrix=Matrix.Translation(hit[0] + Vector((0, 0.03, 0))))
        me2 = mesh_from_bm(bm, lamp_ob.name + '_Projector'); me2.materials.append(M['lens'])
        new_obj(me2.name, me2, C, lamp_ob.parent)
        # LED light guide following lamp upper edge
        pts = []
        for u in np.linspace(0.34, 1.45, 40):
            z = np.interp(u, HL_U, HL_HI) - 0.010
            # find surface point with given u, z: march along plan curve
            best = None
            for ax in np.linspace(0.25, 0.9, 120):
                L = u - ax
                if L < 0 or L > 0.66:
                    continue
                hit = bvh.ray_cast(Vector((s * ax, L2Y(L) - 0.4, z)), Vector((0, 1, 0)), 0.8)
                if hit[0] is not None:
                    Lh = hit[0].y + FA
                    err = abs((ax + Lh) - u)
                    if best is None or err < best[0]:
                        best = (err, hit[0], hit[1])
            if best and best[0] < 0.02:
                pts.append(best[1] - best[2] * 0.012)
        if len(pts) > 3:
            cu = bpy.data.curves.new(lamp_ob.name + '_DRL', 'CURVE'); cu.dimensions = '3D'
            sp = cu.splines.new('POLY'); sp.points.add(len(pts) - 1)
            for p, co in zip(sp.points, pts):
                p.co = (*co, 1)
            cu.bevel_depth = 0.0045; cu.bevel_resolution = 2
            cu.materials.append(M['led'])
            new_obj(cu.name, cu, C, lamp_ob.parent)
    return ob


def build_mirror(side, M, C, parent):
    s = 1 if side == 'L' else -1
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=1.0)
    for v in bm.verts:
        x, y, z = v.co
        if y > 0:
            y *= 0.35       # flat-ish glass side faces rearward
        v.co = (x * 0.115, y * 0.075, z * 0.068)
    bmesh.ops.transform(bm, matrix=Matrix.Translation((s * 0.915, L2Y(1.47), 1.035)) @ Matrix.Rotation(s * -0.12, 4, 'Z'), verts=bm.verts)
    # stalk
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((s * 0.835, L2Y(1.47), 1.0)) @ Matrix.Diagonal((0.08, 0.06, 0.035, 1)))
    me = mesh_from_bm(bm, 'Mirror_' + side); me.materials.append(M['trim_gloss'])
    ob = new_obj(me.name, me, C, parent); shade_smooth(ob, 60)
    # mirror glass
    bm = bmesh.new()
    bmesh.ops.create_circle(bm, cap_ends=True, segments=32, radius=1.0)
    for v in bm.verts:
        v.co = (v.co.x * 0.10, 0, v.co.y * 0.055)
    bmesh.ops.transform(bm, matrix=Matrix.Translation((s * 0.915, L2Y(1.47) + 0.027, 1.035)), verts=bm.verts)
    me = mesh_from_bm(bm, 'Mirror_Glass_' + side); me.materials.append(M['chrome'])
    new_obj(me.name, me, C, parent)


def build_handles(M, C, parent, bvh):
    bm = bmesh.new()
    for s in (1, -1):
        for L in (2.02, 2.95):
            z = 0.905 + (L - 2.0) * 0.03
            hit = bvh.ray_cast(Vector((s * 1.5, L2Y(L), z)), Vector((-s, 0, 0)))
            if hit[0] is None:
                continue
            geo = bmesh.ops.create_uvsphere(bm, u_segments=16, v_segments=8, radius=1.0)
            mat = Matrix.Translation(hit[0] + hit[1] * 0.006) @ Matrix.Diagonal((0.012, 0.075, 0.016, 1))
            bmesh.ops.transform(bm, matrix=mat, verts=geo['verts'])
    me = mesh_from_bm(bm, 'Door_Handles'); me.materials.append(M['paint'])
    ob = new_obj('Door_Handles', me, C, parent); shade_smooth(ob, 80)


# --------------------------------------------------------------------------
# SCENE
# --------------------------------------------------------------------------
def build(out_dir):
    bpy.ops.wm.read_factory_settings(use_empty=True)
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

    # ---- raw body + arches ----
    bm = build_body_raw()
    me = mesh_from_bm(bm, 'Body_Volume'); me.materials.append(M['paint'])
    vol = new_obj('Body_Volume', me, C_ref, root)
    cut = new_obj('ArchCutter', wheel_arch_cutter(M), C_ref, root)
    bo = vol.modifiers.new('arches', 'BOOLEAN'); bo.operation = 'DIFFERENCE'; bo.solver = 'EXACT'
    bo.object = cut; bo.material_mode = 'TRANSFER'
    apply_mods(vol)
    bpy.data.objects.remove(cut)
    vol.hide_render = True; vol.hide_set(True); vol.hide_viewport = True

    # ---- classify faces ----
    bm = bmesh.new(); bm.from_mesh(vol.data)
    bisect_seams(bm)
    bm.normal_update()
    bm.faces.ensure_lookup_table()
    well_idx = [i for i, m in enumerate(vol.data.materials) if m and m.name.startswith('Wheel_Well')]
    labels = {}
    flab = []
    for f in bm.faces:
        c = f.calc_center_median(); n = f.normal
        flab.append(classify(c, n, f.material_index in well_idx))
    clean_labels(bm, flab)
    snap_curved_seams(bm, flab)
    smooth_seams(bm, flab)
    for i, lab in enumerate(flab):
        labels.setdefault(lab, []).append(i)
    parts = {}
    for lab, idxs in labels.items():
        b2 = bm.copy(); b2.faces.ensure_lookup_table()
        keep = set(idxs)
        bmesh.ops.delete(b2, geom=[f for f in b2.faces if f.index not in keep], context='FACES')
        # panel-gap roll: pull boundary verts slightly inward
        if not lab.startswith('Wheel'):
            b2.normal_update()
            bverts = [v for v in b2.verts if any(e.is_boundary for e in v.link_edges)]
            for v in bverts:
                v.co -= v.normal * 0.0025
        b2.faces.ensure_lookup_table()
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
    for k in ('bumper_rear_seam_L', 'bumper_shell_t', 'grille_top_z', 'grille_bot_z', 'grille_top_halfw',
              'grille_bot_halfw', 'opening_depth', 'emblem_z'):
        bumper['p_' + k] = P[k]
    build_front_bumper(bumper, vol, M, C_fb, C_fbc)
    # hide cutter collection in renders/viewport
    bpy.context.view_layer.layer_collection.children['Prius_ZVW51'].children['Front_Bumper'].children['Front_Bumper_Cutters'].hide_viewport = True

    # ---- lamps ----
    for lab, ob in list(parts.items()):
        if lab.startswith('Headlight'):
            lamp_interior(ob, M, C_lamps, 'head')
        elif lab.startswith('Tail_Light'):
            lamp_interior(ob, M, C_lamps, 'tail')

    # ---- mirrors / handles ----
    for s in ('L', 'R'):
        build_mirror(s, M, C_body, root)
    bmv = bmesh.new(); bmv.from_mesh(vol.data)
    bvh = BVHTree.FromBMesh(bmv)
    build_handles(M, C_body, root, bvh)

    # ---- wheels ----
    R = P['tyre_radius']
    for name, L, tr, s in (('Wheel_FL', FA, P['track_front'], 1), ('Wheel_FR', FA, P['track_front'], -1),
                           ('Wheel_RL', RA, P['track_rear'], 1), ('Wheel_RR', RA, P['track_rear'], -1)):
        build_wheel(name, (s * (tr / 2 - P['tyre_width'] / 2 + 0.105), L2Y(L), R), s, M, C_wheels)

    # ---- environment ----
    bm = bmesh.new(); bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=40)
    me = mesh_from_bm(bm, 'Ground'); me.materials.append(M['ground']); new_obj('Ground', me, C_env)
    world = bpy.data.worlds.new('World'); sc.world = world; world.use_nodes = True
    nt = world.node_tree; bg = nt.nodes['Background']
    sky = nt.nodes.new('ShaderNodeTexSky'); sky.sky_type = 'NISHITA'
    sky.sun_elevation = math.radians(38); sky.sun_rotation = math.radians(150); sky.sun_size = math.radians(3)
    sky.air_density = 1.2; sky.dust_density = 2.0; sky.sun_intensity = 0.35
    nt.links.new(sky.outputs['Color'], bg.inputs['Color']); bg.inputs['Strength'].default_value = 0.16
    for name, loc, rot, size, e in (('Softbox_Top', (0, 1.3, 6.0), (0, 0, 0), (3.0, 7.0), 300),
                                    ('Softbox_Left', (6.0, 0.5, 2.6), (0, math.radians(68), 0), (2.0, 5.0), 180),
                                    ('Softbox_Front', (-2.5, -6.5, 2.2), (math.radians(72), 0, math.radians(-20)), (3.0, 1.5), 120)):
        ld = bpy.data.lights.new(name, 'AREA'); ld.shape = 'RECTANGLE'; ld.size, ld.size_y = size; ld.energy = e
        lo = bpy.data.objects.new(name, ld); C_env.objects.link(lo); lo.location = loc
        lo.rotation_euler = rot
    # aim front softbox
    _aim(bpy.data.objects['Softbox_Front'], Vector((0, 0, 0.6)))
    _aim(bpy.data.objects['Softbox_Left'], Vector((0, 1.3, 0.7)))

    # ---- cameras ----
    cams = {
        'Cam_Front': ((0.0, -7.8, 0.95), (0, -0.1, 0.70), 70),
        'Cam_Front34': ((4.6, -5.6, 1.35), (0.15, 0.55, 0.62), 50),
        'Cam_Side': ((9.5, 1.35, 0.95), (0, 1.35, 0.72), 60),
        'Cam_Rear34': ((-4.8, 7.6, 1.6), (0, 1.6, 0.7), 50),
        'Cam_Bumper': ((1.9, -2.6, 0.95), (0.0, -0.75, 0.45), 45),
        'Cam_Bumper_Front': ((0.0, -4.2, 0.55), (0.0, -0.8, 0.48), 50),
    }
    for n, (loc, tgt, lens) in cams.items():
        cd = bpy.data.cameras.new(n); cd.lens = lens
        co = bpy.data.objects.new(n, cd); C_env.objects.link(co); co.location = loc
        _aim(co, Vector(tgt))
    sc.camera = bpy.data.objects['Cam_Front34']

    # ---- render settings ----
    sc.render.engine = 'CYCLES'
    sc.cycles.samples = 64; sc.cycles.use_denoising = True
    sc.render.resolution_x, sc.render.resolution_y = 1600, 1000
    sc.view_settings.view_transform = 'AgX'; sc.view_settings.look = 'AgX - Medium High Contrast'
    sc.view_settings.exposure = -0.35

    # embed generator script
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
    ap.add_argument('--only', default='')
    a = ap.parse_args(argv)
    build(a.out)
    if a.export:
        print('STL:', export_bumper(a.out))
    if a.render:
        render_all(a.out, a.quick)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(a.out, 'Prius_ZVW51.blend'), compress=True)
    print('DONE')
