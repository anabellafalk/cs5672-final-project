import blenderproc as bproc  # must be the very first line of the file
# Blender test: render one ABO chair on a floor from 2 angles, with its mask.
#
# Run from the repo folder in Colab:
#     blenderproc run blender/test_render.py
#
# Outputs (to Drive, cv_project/abo/test_render/):
#     rgb_<i>.npy   rendered image
#     seg_<i>.npy   mask: 0 = background, ADE20K class id + 1 = object
import csv
import os

import bpy
import numpy as np
from mathutils import Vector

ABO = "/content/drive/MyDrive/cv_project/abo"
OUT = f"{ABO}/test_render"
ANGLES = [0, 90]          # degrees around the object
CAM_HEIGHT = 1.4          # meters, roughly eye level

bproc.init()

# 1. Pick the first chair from the model list
with open("outputs/abo_models.csv") as f:
    chairs = [r for r in csv.DictReader(f) if r["role"] == "target" and r["abo_type"] == "CHAIR"]
m = chairs[0]
print("Rendering", m["model_id"], m["ade_class"])

# 2. Load the 3D model
bpy.ops.import_scene.gltf(filepath=f"{ABO}/models/{m['model_id']}.glb")
imported = list(bpy.context.selected_objects)
objs = bproc.object.convert_to_meshes([o for o in imported if o.type == "MESH"])
for o in objs:
    o.set_cp("category_id", int(m["ade_class_id"]) + 1)   # mask label for this object

# 3. Center it and stand it on the floor (z = 0)
corners = np.concatenate([o.get_bound_box() for o in objs])
lo, hi = corners.min(0), corners.max(0)
shift = Vector((-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]))
for o in imported:
    if o.parent is None:
        o.location += shift
bpy.context.view_layer.update()
height = hi[2] - lo[2]
size = float(max(hi - lo))

# 4. Floor and lights
floor = bproc.object.create_primitive("PLANE", scale=[4, 4, 1])
floor.set_cp("category_id", 0)
sun = bproc.types.Light()
sun.set_type("SUN")
sun.set_energy(3)
sun.set_rotation_euler([0.6, 0.2, 0.8])
lamp = bproc.types.Light()
lamp.set_type("POINT")
lamp.set_location([2, -2, 3])
lamp.set_energy(400)

# 5. Cameras: circle around the object at eye level, aimed at its middle
bproc.camera.set_resolution(640, 480)
center = np.array([0.0, 0.0, height / 2])
radius = 2.0 * size + 0.8
for deg in ANGLES:
    a = np.radians(deg)
    loc = np.array([radius * np.sin(a), -radius * np.cos(a), CAM_HEIGHT])
    rot = bproc.camera.rotation_from_forward_vec(center - loc)
    bproc.camera.add_camera_pose(bproc.math.build_transformation_mat(loc, rot))

# 6. Render the image and the mask
bproc.renderer.set_max_amount_of_samples(64)
bproc.renderer.enable_segmentation_output(map_by=["category_id"], default_values={"category_id": 0})
data = bproc.renderer.render()

os.makedirs(OUT, exist_ok=True)
for i, (rgb, seg) in enumerate(zip(data["colors"], data["category_id_segmaps"])):
    np.save(f"{OUT}/rgb_{i}.npy", rgb)
    np.save(f"{OUT}/seg_{i}.npy", seg)
print("Saved", len(data["colors"]), "views to", OUT)