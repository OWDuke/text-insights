"""Stage 00 - coordinate frame / dimension rig / reference cameras.
    blender -b -P scripts/s00_build_rig.py
Outputs 00_global/cameras.blend and 00_global/renders/*.png"""
import bpy, bmesh, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vcs_common import *

sc = reset_scene()
dims = load_json('00_global', 'dimensions.json'); cams = load_json('00_global', 'cameras.json')
S = dims['spec_2017_us']; OF = dims['derived']['front_overhang']; OR = dims['derived']['rear_overhang']
WB = S['wheelbase']; L = S['length']; Wd = S['width_without_mirrors']; H = S['height_stock']

C_rig = coll('00_Dimension_Rig'); C_cam = coll('00_Cameras'); C_photo = coll('00_Photo_Cameras_PERSPECTIVE')
M_box = mat('Rig_Box', (0.15, 0.45, 0.95), emit=(0.15, 0.45, 0.95), estr=1.0)
M_whl = mat('Rig_Wheel', (0.9, 0.35, 0.1), emit=(0.9, 0.35, 0.1), estr=1.0)
M_gnd = mat('Ground', (0.55, 0.56, 0.58), rough=0.9)
M_axis = {a: mat('Axis_' + a, c, emit=c, estr=2.0) for a, c in (('X', (1, 0.1, 0.1)), ('Y', (0.1, 0.8, 0.1)), ('Z', (0.15, 0.3, 1)))}

# origin + axes
o = bpy.data.objects.new('VCS_Origin', None); C_rig.objects.link(o); o.empty_display_type = 'ARROWS'; o.empty_display_size = 0.6
o['frame'] = dims['frame']
for a, v in (('X', (1, 0, 0)), ('Y', (0, 1, 0)), ('Z', (0, 0, 1))):
    bm = bmesh.new()
    rot = Vector((0, 0, 1)).rotation_difference(Vector(v)).to_matrix().to_4x4()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=12, radius1=0.012, radius2=0.012, depth=0.6,
                          matrix=rot @ Matrix.Translation((0, 0, 0.3)))
    bmesh.ops.create_cone(bm, cap_ends=True, segments=12, radius1=0.035, radius2=0.0, depth=0.08,
                          matrix=rot @ Matrix.Translation((0, 0, 0.64)))
    obj_from_bm(bm, 'Axis_' + a, C_rig, M_axis[a])

# dimension box (bounding envelope from factory dims; overhang split ESTIMATED)
x0, x1 = -WB - OR, OF
bm = bmesh.new()
bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation(((x0 + x1) / 2, 0, H / 2)) @ Matrix.Diagonal((x1 - x0, Wd, H, 1)))
box = obj_from_bm(bm, 'Dimension_Box_4540x1760x1475', C_rig, M_box)
mod = box.modifiers.new('wire', 'WIREFRAME'); mod.thickness = 0.008
box['length'] = L; box['width'] = Wd; box['height'] = H
box['note'] = 'Factory overall dims (2017 US). Front/rear overhang split ESTIMATED from blueprint ratio.'

# wheel reference discs at stock tyre radius and published tracks (ESTIMATED tracks)
r = 0.317
for nm, X, tr in (('FL', 0.0, dims['track_front']), ('FR', 0.0, -dims['track_front']),
                  ('RL', -WB, dims['track_rear']), ('RR', -WB, -dims['track_rear'])):
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=False, segments=64, radius1=r, radius2=r, depth=0.195,
                          matrix=Matrix.Translation((X, tr / 2, r)) @ Matrix.Rotation(math.pi / 2, 4, 'X'))
    w = obj_from_bm(bm, 'Wheel_Ref_' + nm, C_rig, M_whl)
    m2 = w.modifiers.new('wire', 'WIREFRAME'); m2.thickness = 0.006
# axle lines
for nm, X in (('Front_Axle', 0.0), ('Rear_Axle', -WB)):
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=8, radius1=0.006, radius2=0.006, depth=1.8,
                          matrix=Matrix.Translation((X, 0, r)) @ Matrix.Rotation(math.pi / 2, 4, 'X'))
    obj_from_bm(bm, nm + '_Line', C_rig, M_whl)
bm = bmesh.new(); bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=12)
g = obj_from_bm(bm, 'Ground', C_rig, M_gnd); g.location = (-1.35, 0, -0.001)

std = standard_cameras(C_cam)
for c in cams['cameras']:
    photo_camera(c, C_photo)

setup_render(sc)
out = os.path.join(G00, 'renders'); os.makedirs(out, exist_ok=True)
for k, cam in std.items():
    render(sc, cam, os.path.join(out, f'00_{k}.png'))
wireframe_render(sc, [box] + [o for o in C_rig.objects if o.name.startswith('Wheel_Ref')], std['FRONT_3Q'],
                 os.path.join(out, '00_WIREFRAME.png'))
# rig seen through the fitted photo cameras (for overlay on the PERSPECTIVE photos)
g.hide_render = True
for co in C_photo.objects:
    render(sc, co, os.path.join(out, f"raw_overlay_{co['photo'][:-4]}.png"), co['W'], co['H'], transparent=True)
g.hide_render = False
sc.render.resolution_x, sc.render.resolution_y = 1200, 750
sc.camera = std['FRONT_3Q']
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(G00, 'cameras.blend'), compress=True)
print('DONE00')
