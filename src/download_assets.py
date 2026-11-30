"""Download free room assets from Poly Haven (CC0) for the Blender scenes.

Picks N_EACH floor textures, wall textures, and indoor HDRI lighting maps
(seeded, so the same ones every run) at 1K resolution.

Usage:  python -m src.download_assets

Outputs:
  - {DRIVE_DIR}/abo/assets/textures/<asset_id>/{color,rough,normal}.jpg
  - {DRIVE_DIR}/abo/assets/hdris/<asset_id>.hdr
  - outputs/scene_assets.json   (which assets are floors, walls, HDRIs)
"""
import json
import os
import random
import urllib.request

from src.config import DRIVE_DIR, OUTPUTS

ASSET_DIR = f"{DRIVE_DIR}/abo/assets"
API = "https://api.polyhaven.com"
HEADERS = {"User-Agent": "cs5672-final-project (Cornell course project)"}
N_EACH = 6
RES = "1k"
SEED = 42
# Poly Haven map name -> our file name
TEXTURE_MAPS = {"Diffuse": "color", "Rough": "rough", "nor_gl": "normal"}


def get_json(url):
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def fetch(url, dest):
    if os.path.exists(dest):
        return
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=120) as r, open(dest + ".part", "wb") as f:
        f.write(r.read())
    os.replace(dest + ".part", dest)


def pick(assets, include, exclude, rng, category=None):
    """Assets whose name contains an include word and no exclude word, seeded sample."""
    ids = sorted(
        a for a, info in assets.items()
        if any(k in a for k in include)
        and not any(k in a for k in exclude)
        and (category is None or category in [c.lower() for c in info.get("categories", [])])
    )
    print(f"  {include[:3]}...: {len(ids)} available")
    return rng.sample(ids, min(N_EACH, len(ids)))


def download_texture(asset_id):
    files = get_json(f"{API}/files/{asset_id}")
    for ph_name, ours in TEXTURE_MAPS.items():
        url = files[ph_name][RES]["jpg"]["url"]
        fetch(url, f"{ASSET_DIR}/textures/{asset_id}/{ours}.jpg")


def download_hdri(asset_id):
    files = get_json(f"{API}/files/{asset_id}")
    url = files["hdri"][RES]["hdr"]["url"]
    fetch(url, f"{ASSET_DIR}/hdris/{asset_id}.hdr")


def main():
    rng = random.Random(SEED)
    textures = get_json(f"{API}/assets?t=textures")
    hdris = get_json(f"{API}/assets?t=hdris")

    print("Choosing assets:")
    chosen = {
    "floors": pick(textures,
                    include=["wood", "parquet", "laminate", "plank", "carpet", "tile"],
                    exclude=["moss", "grass", "rock", "gravel", "brick", "dirt",
                            "damaged", "rough", "deck", "bark", "log"],
                    rng=rng),
    "walls": pick(textures,
                    include=["plaster", "painted", "wallpaper", "wall_paint"],
                    exclude=["brick", "rock", "stone", "castle", "climbing", "concrete",
                            "damaged", "dirty", "rust", "moss", "weathered", "broken",
                            "cracked", "worn", "distressed", "old"],
                    rng=rng),
    "hdris": pick(hdris,
                    include=["room", "living", "interior", "apartment", "bedroom",
                            "lounge", "studio", "kitchen", "office"],
                    exclude=["church", "kerk", "shop", "factory", "warehouse", "garage",
                            "hangar", "barn", "hayloft", "bridge", "station", "parking",
                            "tunnel", "mall", "gym", "pool", "cathedral", "museum"],
                    rng=rng, category="indoor"),
}

    ok = {"floors": [], "walls": [], "hdris": []}
    for kind, ids in chosen.items():
        for asset_id in ids:
            try:
                (download_hdri if kind == "hdris" else download_texture)(asset_id)
                ok[kind].append(asset_id)
                print(f"  downloaded {kind[:-1]}: {asset_id}")
            except Exception as e:
                print(f"  skipped {asset_id}: {e}")

    os.makedirs(OUTPUTS, exist_ok=True)
    with open(f"{OUTPUTS}/scene_assets.json", "w") as f:
        json.dump(ok, f, indent=1)
    print({k: len(v) for k, v in ok.items()}, "assets saved to", ASSET_DIR)


if __name__ == "__main__":
    main()