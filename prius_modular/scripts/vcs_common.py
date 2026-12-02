"""Shared Blender helpers for the modular Prius project (run inside Blender 4.2).
Frame: +X forward, +Y left, +Z up, metres. Origin: ground below front-axle centre, stock height."""
import bpy, bmesh, json, math, os
from mathutils import Vector, Matrix

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G00 = os.path.join(ROOT, '00_global')


def load_json(*p):
    return json.load(open(os.path.join(ROOT, *p)))


def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.unit_settings.system = 'METRIC'; sc.unit_settings.length_unit = 'MILLIMETERS'
    return sc


def coll(name, parent=None):
    c = bpy.data.collections.get(name) or bpy.data.collections.new(name)
    if c.name not in [x.name for x in (parent or bpy.context.scene.collection).children]:
        (parent or bpy.context.scene.collection).children.link(c)
    return c


def mat(name, color, rough=0.5, metal=0.0, emit=None, estr=0.0, alpha=1.0, coat=0.0):
    m = bpy.data.materials.get(name)
    if m:
        return m
    m = bpy.data.materials.new(name); m.use_nodes = True
    b = m.node_tree.nodes['Principled BSDF']
    b.inputs['Base Color'].default_value = (*color, 1); b.inputs['Roughness'].default_value = rough
    b.inputs['Metallic'].default_value = metal; b.inputs['Coat Weight'].default_value = coat
    if emit:
        b.inputs['Emission Color'].default_value = (*emit, 1); b.inputs['Emission Strength'].default_value = estr
    if alpha < 1:
        b.inputs['Alpha'].default_value = alpha
    return m


def obj_from_bm(bm, name, collection, material=None):
    me = bpy.data.meshes.new(name); bm.to_mesh(me); me.update()
    ob = bpy.data.objects.new(name, me); collection.objects.link(ob)
    if material:
        me.materials.append(material)
    return ob


def look_at(ob, target):
    d = Vector(target) - ob.location
    ob.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()


def add_camera(name, loc, target, lens=50, ortho=None, collection=None):
    cd = bpy.data.cameras.new(name)
    if ortho:
        cd.type = 'ORTHO'; cd.ortho_scale = ortho
    else:
        cd.lens = lens
    co = bpy.data.objects.new(name, cd); (collection or bpy.context.scene.collection).objects.link(co)
    co.location = loc; look_at(co, target)
    return co


def standard_cameras(collection, centre=(-0.9, 0, 0.7)):
    cx, cy, cz = centre
    return dict(
        FRONT=add_camera('Cam_FRONT', (12.0, 0, 0.78), (12.0 - 1, 0, 0.78), ortho=2.9, collection=collection),
        SIDE=add_camera('Cam_SIDE', (cx, 15.0, 0.70), (cx, 0, 0.70), ortho=5.2, collection=collection),
        FRONT_3Q=add_camera('Cam_FRONT_3Q', (cx + 6.2, -4.6, 1.7), (cx + 0.2, 0.0, 0.55), lens=45, collection=collection),
    )


def photo_camera(c, collection):
    """Blender camera reproducing an OpenCV pinhole camera from cameras.json."""
    R = Matrix(c['R_world_to_cam']); C = Vector(c['cam_center_world'])
    Rbc = R.transposed() @ Matrix(((1, 0, 0), (0, -1, 0), (0, 0, -1)))   # blender cam -> world
    cd = bpy.data.cameras.new('PhotoCam_' + c['name']); cd.sensor_fit = 'HORIZONTAL'; cd.sensor_width = 36
    cd.lens = c['fx'] / c['W'] * 36
    cd.shift_x = (c['W'] / 2 - c['cx']) / c['W']; cd.shift_y = (c['cy'] - c['H'] / 2) / c['W']
    co = bpy.data.objects.new('PhotoCam_' + c['name'], cd); collection.objects.link(co)
    co.matrix_world = Matrix.Translation(C) @ Rbc.to_4x4()
    img_path = os.path.join(ROOT, 'references', 'photos', c['name'] + '.jpg')
    if os.path.exists(img_path):
        img = bpy.data.images.load(img_path, check_existing=True)
        cd.show_background_images = True
        bg = cd.background_images.new(); bg.image = img; bg.alpha = 0.6
    co['photo'] = c['name'] + '.jpg'; co['W'] = c['W']; co['H'] = c['H']
    co['note'] = 'PERSPECTIVE photograph camera (fitted), not orthographic'
    return co


def setup_render(sc, w=1200, h=750, samples=48):
    sc.render.engine = 'CYCLES'; sc.cycles.samples = samples; sc.cycles.use_denoising = True
    sc.render.resolution_x, sc.render.resolution_y = w, h; sc.render.resolution_percentage = 100
    sc.view_settings.view_transform = 'AgX'
    if not sc.world:
        w_ = bpy.data.worlds.new('World'); sc.world = w_; w_.use_nodes = True
        bg = w_.node_tree.nodes['Background']; bg.inputs['Color'].default_value = (0.82, 0.84, 0.88, 1)
        bg.inputs['Strength'].default_value = 0.9
    if 'Key_Light' not in bpy.data.objects:
        ld = bpy.data.lights.new('Key_Light', 'SUN'); ld.energy = 3.0; ld.angle = math.radians(8)
        lo = bpy.data.objects.new('Key_Light', ld); sc.collection.objects.link(lo)
        lo.rotation_euler = (math.radians(40), math.radians(10), math.radians(-35))


def render(sc, cam, path, w=None, h=None, transparent=False):
    if w:
        sc.render.resolution_x, sc.render.resolution_y = w, h
    sc.camera = cam if isinstance(cam, bpy.types.Object) else bpy.data.objects[cam]
    sc.render.film_transparent = transparent
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)
    sc.render.film_transparent = False


def wireframe_render(sc, objects, cam, path, thickness=0.004):
    """Temporarily add emissive wireframe copies of objects and render."""
    wm = mat('_Wire_Emit', (1, 1, 1), emit=(0.1, 0.35, 0.9), estr=2.5)
    base = mat('_Wire_Base', (0.92, 0.92, 0.93), rough=0.8)
    tmp = []; saved = {}
    for o in objects:
        if o.type != 'MESH' or o.hide_render:
            continue
        saved[o.name] = [s.material for s in o.material_slots]
        for s in o.material_slots:
            s.material = base
        w = o.copy(); w.data = o.data.copy(); bpy.context.scene.collection.objects.link(w)
        w.data.materials.clear(); w.data.materials.append(wm)
        mod = w.modifiers.new('wire', 'WIREFRAME'); mod.thickness = thickness; mod.use_replace = True
        tmp.append(w)
    render(sc, cam, path)
    for w in tmp:
        bpy.data.objects.remove(w)
    for n, ms in saved.items():
        o = bpy.data.objects[n]
        for s, m in zip(o.material_slots, ms):
            s.material = m
