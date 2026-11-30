# Experiment 2: run DPT on the Blender scene images and score the target per viewpoint.
# Usage: python -m src.eval_pose ROOT --model large|hybrid [--save-preds DIR]
import argparse, glob, os
import numpy as np, pandas as pd
from PIL import Image
from tqdm import tqdm
from transformers import AutoConfig
from src.config import MODEL_NAME

def index_files(root):
    imgs, masks = {}, {}
    for p in glob.glob(f"{root}/**/*.png", recursive=True):
        name = os.path.splitext(os.path.basename(p))[0]   # file name without .png
        parent = os.path.basename(os.path.dirname(p))
        if parent == "images":
            imgs[name] = p
        elif parent == "masks":
            masks[name] = p
    return imgs, masks

def iou(a, b):
    union = (a | b).sum()
    return (a & b).sum() / union if union else np.nan

def gt_offset(df, masks, n=30):
    """Masks store class ids as either ade_class_id or ade_class_id+1; check which."""
    hits = {0: 0, 1: 0}
    for r in df.head(n).itertuples():
        m = np.array(Image.open(masks[r.file]))
        for off in hits:
            hits[off] += int((m == r.ade_class_id + off).any())
    return max(hits, key=hits.get)

def get_predictor(name):
    if name == "upernet":
        from src.upernet import load_upernet, predict_upernet
        processor, model, device = load_upernet()
        return lambda img: predict_upernet(img, processor, model, device)
    if name == "large":
        from src.dpt import load_dpt, predict
        processor, model, device = load_dpt()
        return lambda img: predict(img, processor, model, device)
    from src.dpt_hybrid import load_hybrid, predict_hybrid
    model, device = load_hybrid()
    return lambda img: predict_hybrid(img, model, device)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--model", choices=["large", "hybrid", "upernet"], default="large")
    ap.add_argument("--save-preds", default=None)
    args = ap.parse_args()

    df = pd.read_csv("outputs/abo_scenes.csv")
    df["file"] = df.file.map(lambda f: os.path.splitext(f)[0])   # drop .png if present
    imgs, masks = index_files(args.root)
    missing = [f for f in df.file if f not in imgs or f not in masks]
    print(f"found {len(imgs)} images, {len(masks)} masks, {len(missing)} missing")
    assert not missing, missing[:5]

    off = gt_offset(df, masks)
    print(f"target value in masks = ade_class_id + {off}")

    names = AutoConfig.from_pretrained(MODEL_NAME).id2label   # same 150 ADE20K classes for both
    run = get_predictor(args.model)
    if args.save_preds:
        os.makedirs(args.save_preds, exist_ok=True)

    rows = []
    for r in tqdm(df.itertuples(), total=len(df)):
        img = Image.open(imgs[r.file]).convert("RGB")
        gt = np.array(Image.open(masks[r.file]))   # 0 = unlabeled, else class+1
        pred = run(img)                             # 0..149

        tval = r.ade_class_id + off
        t_gt, t_pred = gt == tval, pred == (tval - 1)

        if t_gt.any():
            vals, counts = np.unique(pred[t_gt], return_counts=True)
            top = int(vals[counts.argmax()])
            top_frac = counts.max() / t_gt.sum()
            recall = (t_gt & t_pred).sum() / t_gt.sum()
        else:
            top, top_frac, recall = -1, np.nan, np.nan

        lab = gt > 0
        ious = [iou(gt == c, (pred == c - 1) & lab) for c in np.unique(gt[lab])]

        rows.append({
            "file": r.file,
            "model": args.model,
            "target_iou": iou(t_gt, t_pred),
            "target_recall": recall,
            "top_pred_class": top,
            "top_pred_name": names.get(top, "none"),
            "top_pred_frac": top_frac,
            "scene_miou": np.nanmean(ious) if ious else np.nan,
            "pixel_acc": ((pred == gt - 1) & lab).sum() / max(lab.sum(), 1),
        })
        if args.save_preds:
            Image.fromarray(pred.astype(np.uint8)).save(f"{args.save_preds}/{r.file}.png")

    out = df.merge(pd.DataFrame(rows), on="file")
    path = f"outputs/pose_results_{args.model}.csv"
    out.to_csv(path, index=False)
    cols = ["target_iou", "target_recall", "scene_miou", "pixel_acc"]
    print(f"\nsaved {path}")
    print("\n== by viewpoint ==\n", out.groupby("angle_deg")[cols].mean().round(3))
    print("\n== by object type ==\n", out.groupby("abo_type")[cols].mean().round(3))
    print("\n== overall ==\n", out[cols].mean().round(3))
    print("\n== what DPT called each target type (most common) ==")
    print(out.groupby("abo_type").top_pred_name.agg(lambda s: s.value_counts().head(3).to_dict()))

if __name__ == "__main__":
    main()