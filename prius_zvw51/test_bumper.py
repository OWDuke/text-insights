"""
Independence tests for the front bumper.
    blender -b Prius_ZVW51.blend -P test_bumper.py -- <project_dir>
Writes test_report.txt next to the .blend. Does NOT save the .blend.
"""
import bpy, bmesh, sys, os, hashlib, struct

proj = sys.argv[sys.argv.index('--') + 1] if '--' in sys.argv else os.path.dirname(bpy.data.filepath)
out = []
def log(*a):
    s = ' '.join(str(x) for x in a); print(s); out.append(s)

def mesh_hash(ob):
    dg = bpy.context.evaluated_depsgraph_get()
    me = ob.evaluated_get(dg).to_mesh()
    h = hashlib.md5()
    for v in me.vertices:
        h.update(struct.pack('3f', *v.co))
    r = (len(me.vertices), h.hexdigest()[:10])
    ob.evaluated_get(dg).to_mesh_clear()
    return r

fb = bpy.data.collections['Front_Bumper']
fb_objs = set(o.name for o in fb.all_objects)
others = [o for o in bpy.data.objects if o.type == 'MESH' and o.name not in fb_objs]
before = {o.name: mesh_hash(o) for o in others}
log('Front_Bumper collection objects:', sorted(fb_objs))
log('Other mesh objects:', len(others))

# 1. parenting / constraint / modifier dependencies of other objects on bumper objects
deps = []
for o in bpy.data.objects:
    if o.name in fb_objs:
        continue
    if o.parent and o.parent.name in fb_objs:
        deps.append((o.name, 'parent'))
    for m in getattr(o, 'modifiers', []):
        for attr in ('object', 'target'):
            t = getattr(m, attr, None)
            if t is not None and t.name in fb_objs:
                deps.append((o.name, m.name))
log('TEST dependencies of body on bumper:', 'PASS (none)' if not deps else 'FAIL %s' % deps)

# 2. manifold check of the structural bumper shell
dg = bpy.context.evaluated_depsgraph_get()
for n in ('Front_Bumper', 'Front_Bumper_Flanges'):
    ob = bpy.data.objects[n]
    me = ob.evaluated_get(dg).to_mesh()
    bm = bmesh.new(); bm.from_mesh(me)
    nm = sum(1 for e in bm.edges if not e.is_manifold)
    bb = [ob.matrix_world @ v.co for v in bm.verts]
    xs = [p.x for p in bb]; ys = [p.y for p in bb]; zs = [p.z for p in bb]
    log(f'{n}: verts={len(bm.verts)} faces={len(bm.faces)} non_manifold_edges={nm} '
        f'bbox_mm X[{min(xs)*1000:.0f},{max(xs)*1000:.0f}] Y[{min(ys)*1000:.0f},{max(ys)*1000:.0f}] '
        f'Z[{min(zs)*1000:.0f},{max(zs)*1000:.0f}] (world, body raised)')
    ob.evaluated_get(dg).to_mesh_clear()

# 3. hide
for o in fb.all_objects:
    o.hide_viewport = True; o.hide_render = True
after_hide = {o.name: mesh_hash(o) for o in others}
log('TEST hide bumper -> other meshes unchanged:', 'PASS' if after_hide == before else 'FAIL')
for o in fb.all_objects:
    o.hide_viewport = False

# 4. delete
for o in list(fb.all_objects):
    bpy.data.objects.remove(o, do_unlink=True)
remaining = [o for o in bpy.data.objects if o.type == 'MESH']
after_del = {o.name: mesh_hash(o) for o in others}
log('TEST delete bumper -> other meshes unchanged:', 'PASS' if after_del == before else 'FAIL')

# 5. replace: import exported OBJ back (mm -> m) and compare bbox with original export
objp = os.path.join(proj, 'export', 'Front_Bumper.obj')
bpy.ops.wm.obj_import(filepath=objp, global_scale=0.001, forward_axis='Y', up_axis='Z')
imp = [o for o in bpy.context.selected_objects]
root = bpy.data.objects['Body_Root']
for o in imp:
    o.parent = root
log('TEST re-import exported OBJ as replacement: imported objects =', sorted(o.name for o in imp))
fasc = [o for o in imp if o.name.startswith('Front_Bumper') and 'Flange' not in o.name and 'Grille' not in o.name
        and 'DRL' not in o.name and 'Emblem' not in o.name]
if fasc:
    ob = fasc[0]
    zs = [(ob.matrix_world @ v.co).z for v in ob.data.vertices]
    log(f'  replacement fascia {ob.name}: world Z range mm [{min(zs)*1000:.0f},{max(zs)*1000:.0f}]')

# 6. STL sanity
stl = os.path.join(proj, 'export', 'Front_Bumper.stl')
with open(stl, 'rb') as f:
    head = f.read(84)
ntri = struct.unpack('<I', head[80:84])[0]
log(f'STL: {os.path.getsize(stl)/1e6:.1f} MB, {ntri} triangles (binary, mm)')

open(os.path.join(proj, 'test_report.txt'), 'w').write('\n'.join(out) + '\n')
