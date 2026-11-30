# Collect every scene's meta JSON into outputs/abo_scenes.csv (one row per image).
# Usage: python -m src.collect_scenes ROOT   (ROOT = any folder that contains scenes/meta/*.json)
import glob, json, os, sys
import pandas as pd

def main(root):
    rows, seen = [], set()
    for path in sorted(glob.glob(f"{root}/**/meta/scene*.json", recursive=True)):
        m = json.load(open(path))
        if m["scene"] in seen:          # skip duplicates if a scene appears twice
            continue
        seen.add(m["scene"])
        for v in m["views"]:
            rows.append({
                "scene": m["scene"],
                "view": v["view"],
                "angle_deg": v["angle_deg"],
                "file": os.path.basename(v["file"]),
                "target_frac": v["target_frac"],
                "model_id": m["model_id"],
                "abo_type": m["abo_type"],
                "ade_class": m["ade_class"],
                "ade_class_id": m["ade_class_id"],
                "floor": m["floor"],
                "wall": m["wall"],
                "hdri": m["hdri"],
                "n_distractors": len(m["distractors"]),
            })
    df = pd.DataFrame(rows)
    os.makedirs("outputs", exist_ok=True)
    df.to_csv("outputs/abo_scenes.csv", index=False)
    print(len(seen), "scenes,", len(df), "images")
    print(df.groupby("abo_type").scene.nunique())

if __name__ == "__main__":
    main(sys.argv[1])