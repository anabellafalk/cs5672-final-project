import blenderproc as bproc  # must be the very first line of the file
# Render the pose dataset: each ABO target object in a textured room with
# distractors, photographed from N_VIEWS angles. Saves image + mask per view.
#
# Run from the repo folder in Colab:
#     MPLBACKEND=Agg blenderproc run blender/render_scenes.py START COUNT [STEP]
#   e.g.  0 3 29  -> targets 0, 29, 58 (a chair, a sofa, a table) for testing
#         0 200   -> all targets
# Scenes already rendered are skipped, so rerunning after a disconnect is safe.
#
# Outputs (Drive, cv_project/abo/scenes/):
#     images/sceneNNN_vK.png   rendered photo
#     masks/sceneNNN_vK.png    each pixel = ADE20K class id + 1 (0 = unlabeled)
#     meta/sceneNNN.json       target, room assets, distractors, camera angles
import argparse
import csv
import json
import math
import os
import random

import bpy
import imageio
import numpy as np
from mathutils import Vector

ABO = os.environ.get("ABO_DIR", "/content/drive/MyDrive/cv_project/abo")
ASSETS = f"{ABO}/assets"
OUT = f"{ABO}/scenes"
N_VIEWS = 5               # camera angles per object (every 72 degrees)
CAM_HEIGHT = 1.4          # meters, roughly eye level
WALL_H = 3.0              # room height in meters
SEED = 42
WALL_ID, FLOOR_ID = 0 + 1, 3 + 1   # ADE20K wall = 0, floor = 3, stored as id + 1

# Which distractors go in the room, by target type (room-type heuristic)
ROOM_RULES = {
    "CHAIR": ["DESK", "SHELF", "PLANTER"],
    "SOFA": ["CABINET", "SHELF", "PLANTER"],
    "TABLE": ["CABINET", "PLANTER", "SHELF"],
    "LAMP": ["CABINET", "SHELF", "PLANTER"],
    "STOOL_SEATING": ["CABINET", "SHELF", "PLANTER"],
    "OTTOMAN": ["SHELF", "PLANTER", "CABINET"],
    "BED": ["DRESSER", "CABINET", "PLANTER"],
}
RUG_UNDER = {"CHAIR", "SOFA", "TABLE", "OTTOMAN", "BED"}   # these often sit on a rug
YAW = {"N": math.pi, "S": 0.0, "E": math.pi / 2, "W": -math.pi / 2}


# ---------- helpers ----------
def load_model(model_id, category_id):
    """Import a .glb; label its meshes for the mask. Returns all new objects."""
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=f"{ABO}/models/{model_id}.glb")
    new = [o for o in bpy.data.objects if o not in before]
    for o in new:
        if o.type == "MESH":
            o["category_id"] = category_id
    return new


def roots(objs):
    return [o for o in objs if o.parent is None]


def bounds(objs):
    """World-space bounding box (min corner, max corner) of a model."""
    bpy.context.view_layer.update()
    pts = [o.matrix_world @ Vector(c) for o in objs if o.type == "MESH" for c in o.bound_box]
    arr = np.array([p[:] for p in pts])
    return arr.min(0), arr.max(0)


def move_to(objs, x, y):
    """Center the model at (x, y) and stand it on the floor."""
    lo, hi = bounds(objs)
    shift = Vector((x - (lo[0] + hi[0]) / 2, y - (lo[1] + hi[1]) / 2, -lo[2]))
    for o in roots(objs):
        o.location += shift
    return bounds(objs)


def set_yaw(objs, base, yaw):
    for o in roots(objs):
        o.rotation_euler[2] = base[o] + yaw


def delete(objs):
    for o in objs:
        bpy.data.objects.remove(o, do_unlink=True)


def make_material(name, asset_id, sx, sy):
    """Poly Haven texture (color, roughness, normal) tiled sx by sy times."""
    d = f"{ASSETS}/textures/{asset_id}"
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    coord = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (sx, sy, 1)
    nt.links.new(coord.outputs["UV"], mapping.inputs["Vector"])

    def tex(file, non_color):
        n = nt.nodes.new("ShaderNodeTexImage")
        n.image = bpy.data.images.load(f"{d}/{file}")
        if non_color:
            n.image.colorspace_settings.name = "Non-Color"
        nt.links.new(mapping.outputs["Vector"], n.inputs["Vector"])
        return n

    nt.links.new(tex("color.jpg", False).outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(tex("rough.jpg", True).outputs["Color"], bsdf.inputs["Roughness"])
    nmap = nt.nodes.new("ShaderNodeNormalMap")
    nt.links.new(tex("normal.jpg", True).outputs["Color"], nmap.inputs["Color"])
    nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def build_room(half, floor_asset, wall_asset):
    """Square room: textured floor plus 4 walls, open ceiling for HDRI light."""
    floor = bproc.object.create_primitive("PLANE", scale=[half, half, 1])
    floor.blender_obj.data.materials.append(make_material("floor", floor_asset, half, half))
    floor.set_cp("category_id", FLOOR_ID)
    wall_mat = make_material("wall", wall_asset, half, WALL_H / 2)
    for loc, rot in [([0, half, WALL_H / 2], [math.pi / 2, 0, 0]),
                     ([0, -half, WALL_H / 2], [math.pi / 2, 0, math.pi]),
                     ([half, 0, WALL_H / 2], [math.pi / 2, 0, math.pi / 2]),
                     ([-half, 0, WALL_H / 2], [math.pi / 2, 0, -math.pi / 2])]:
        w = bproc.object.create_primitive("PLANE", scale=[half, WALL_H / 2, 1],
                                          location=loc, rotation=rot)
        w.blender_obj.data.materials.append(wall_mat)
        w.set_cp("category_id", WALL_ID)


def overlaps(a, b, gap=0.1):
    return not (a[2] + gap < b[0] or b[2] + gap < a[0] or a[3] + gap < b[1] or b[3] + gap < a[1])


def place_against_wall(objs, half, taken, rng):
    """Put a distractor against a random wall, facing inward, without overlaps."""
    base = {o: o.rotation_euler[2] for o in roots(objs)}
    for _ in range(30):
        side = rng.choice("NSEW")
        set_yaw(objs, base, YAW[side])
        lo, hi = bounds(objs)
        dx, dy = hi[0] - lo[0], hi[1] - lo[1]
        t = rng.uniform(-half + 0.6, half - 0.6)
        x, y = {"N": (t, half - dy / 2 - 0.05), "S": (t, -half + dy / 2 + 0.05),
                "E": (half - dx / 2 - 0.05, t), "W": (-half + dx / 2 + 0.05, t)}[side]
        box = (x - dx / 2, y - dy / 2, x + dx / 2, y + dy / 2)
        inside = -half <= box[0] and box[2] <= half and -half <= box[1] and box[3] <= half
        if inside and not any(overlaps(box, b) for b in taken):
            move_to(objs, x, y)
            taken.append(box)
            return True
    return False


# ---------- main ----------
parser = argparse.ArgumentParser()
parser.add_argument("start", type=int)
parser.add_argument("count", type=int)
parser.add_argument("step", type=int, nargs="?", default=1)
args = parser.parse_args()

with open("outputs/abo_models.csv") as f:
    rows = list(csv.DictReader(f))
targets = [r for r in rows if r["role"] == "target"]
distractors = {}
for r in rows:
    if r["role"] == "distractor":
        distractors.setdefault(r["abo_type"], []).append(r)
with open("outputs/scene_assets.json") as f:
    assets = json.load(f)

for sub in ["images", "masks", "meta"]:
    os.makedirs(f"{OUT}/{sub}", exist_ok=True)

bproc.init()
bproc.camera.set_resolution(640, 480)
bproc.camera.set_intrinsics_from_blender_params(lens=24, lens_unit="MILLIMETERS")  # wide-ish, like phone photos
bproc.renderer.set_max_amount_of_samples(64)

indices = list(range(args.start, len(targets), args.step))[:args.count]
for idx in indices:
    name = f"scene{idx:03d}"
    if os.path.exists(f"{OUT}/meta/{name}.json"):
        print("skip", name, "(already rendered)")
        continue
    t = targets[idx]
    rng = random.Random(SEED + idx)            # same scene every run
    before = set(bpy.data.objects)

    # Target at the room center
    target_cat = int(t["ade_class_id"]) + 1
    target = load_model(t["model_id"], target_cat)
    lo, hi = move_to(target, 0.0, 0.0)
    size = float(max(hi - lo))
    center = np.array([0.0, 0.0, (hi[2] - lo[2]) / 2])
    radius = max(0.8 * size + 0.9, 1.6)               # camera distance from the object
    half = radius + 0.8                          # room half-width: walls beyond the camera

    # Room
    floor_asset = rng.choice(assets["floors"])
    wall_asset = rng.choice(assets["walls"])
    hdri = rng.choice(assets["hdris"])
    build_room(half, floor_asset, wall_asset)
    bproc.world.set_world_background_hdr_img(f"{ASSETS}/hdris/{hdri}.hdr", strength=1.0)
    light = bproc.types.Light()
    light.set_type("AREA")
    light.set_location([0, 0, WALL_H - 0.1])
    light.set_energy(300)
    light.blender_obj.data.size = 2.0

    # Distractors: maybe a rug under the target, then items against the walls
    placed = []
    taken = [(lo[0], lo[1], hi[0], hi[1])]
    if t["abo_type"] in RUG_UNDER and distractors.get("RUG") and rng.random() < 0.7:
        r = rng.choice(distractors["RUG"])
        rug = load_model(r["model_id"], int(r["ade_class_id"]) + 1)
        rlo, rhi = bounds(rug)
        if rhi[2] - rlo[2] < 0.1:               # only if it really lies flat
            set_yaw(rug, {o: o.rotation_euler[2] for o in roots(rug)}, rng.uniform(0, math.pi))
            move_to(rug, 0.0, 0.0)
            placed.append({"model_id": r["model_id"], "abo_type": "RUG"})
        else:
            delete(rug)
    for dtype in ROOM_RULES[t["abo_type"]]:
        if not distractors.get(dtype):
            continue
        for _ in range(3):   # a few tries to find a model that stands on the floor
            r = rng.choice(distractors[dtype])
            objs = load_model(r["model_id"], int(r["ade_class_id"]) + 1)
            dlo, dhi = bounds(objs)
            if dtype != "PLANTER" and dhi[2] - dlo[2] < 0.4:
                delete(objs)            # too flat: e.g. a wall shelf, which would lie on the floor
                continue
            if place_against_wall(objs, half, taken, rng):
                placed.append({"model_id": r["model_id"], "abo_type": dtype})
            else:
                delete(objs)
            break

    # Cameras: N_VIEWS evenly spaced angles at eye level, aimed at the target
    angles = [k * 360.0 / N_VIEWS for k in range(N_VIEWS)]
    for deg in angles:
        a = math.radians(deg)
        loc = np.array([radius * math.sin(a), -radius * math.cos(a), CAM_HEIGHT])
        rot = bproc.camera.rotation_from_forward_vec(center - loc)
        bproc.camera.add_camera_pose(bproc.math.build_transformation_mat(loc, rot))

    # Render and save
    bproc.renderer.enable_segmentation_output(map_by=["category_id"], default_values={"category_id": 0})
    data = bproc.renderer.render()
    views = []
    for v, (rgb, seg) in enumerate(zip(data["colors"], data["category_id_segmaps"])):
        if rgb.dtype != np.uint8:
            rgb = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
        fn = f"{name}_v{v}"
        imageio.imwrite(f"{OUT}/images/{fn}.png", rgb)
        imageio.imwrite(f"{OUT}/masks/{fn}.png", seg.astype(np.uint8))
        views.append({"view": v, "angle_deg": angles[v], "file": fn,
                      "target_frac": round(float((seg == target_cat).mean()), 4)})

    meta = {"scene": name, "target_index": idx, "model_id": t["model_id"],
            "abo_type": t["abo_type"], "ade_class": t["ade_class"],
            "ade_class_id": int(t["ade_class_id"]), "floor": floor_asset,
            "wall": wall_asset, "hdri": hdri, "distractors": placed, "views": views}
    with open(f"{OUT}/meta/{name}.json", "w") as f:
        json.dump(meta, f, indent=1)
    print(f"done {name}: {t['abo_type']}, {len(placed)} distractors, "
          f"target covers {[x['target_frac'] for x in views]} of each view")

    # Clear this scene before the next one
    delete([o for o in bpy.data.objects if o not in before])
    bpy.data.orphans_purge(do_recursive=True)
    bproc.utility.reset_keyframes()