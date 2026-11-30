import os, sys, time, argparse
import numpy as np
import pandas as pd
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)   # so `src.` imports resolve
sys.path.insert(0, HERE)   # so night_map / night_data resolve

from src.dpt import load_dpt, predict          # <- adjust to wherever your code lives
from src.nighttime.night_map import build_lut, CS_NAMES
from src.nighttime.night_data import load_label_trainids

NC = 19  # Cityscapes eval classes; column NC in the confusion matrix = "no mapped prediction"


def confusion(lbl, pred_ade, lut):
    """Rows = true trainId (valid labels only), cols = predicted trainId; col NC = unmapped ADE class."""
    pred = lut[pred_ade].astype(np.int64)
    pred[pred == 255] = NC
    valid = lbl < NC                                  # drops 255 (void and excluded classes)
    idx = lbl[valid].astype(np.int64) * (NC + 1) + pred[valid]
    return np.bincount(idx, minlength=NC * (NC + 1)).reshape(NC, NC + 1)


def class_stats(cm):
    inter = np.diag(cm[:, :NC]).astype(np.float64)
    gt = cm.sum(1).astype(np.float64)
    pr = cm[:, :NC].sum(0).astype(np.float64)
    union = gt + pr - inter
    iou = np.where(union > 0, inter / np.maximum(union, 1), np.nan)
    return inter, union, gt, iou


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="outputs/night_sample.csv")
    ap.add_argument("--out", default="outputs/night_results.csv")
    ap.add_argument("--limit", type=int, default=None, help="first N images only (sanity test)")
    ap.add_argument("--device", default=None, help="cuda | mps | cpu (default: whatever load_dpt picks)")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    if args.limit:
        df = df.head(args.limit)

    lut, unmapped = build_lut(verbose=False)
    processor, model, device = load_dpt(args.device)
    print(f"device={device}  images={len(df)}  "
          f"no-ADE-match classes={[CS_NAMES[t] for t in unmapped]}")

    cm_total = np.zeros((NC, NC + 1), dtype=np.int64)
    per_image, t0 = [], time.time()
    for i, r in enumerate(df.itertuples(), 1):
        img = Image.open(r.image).convert("RGB")
        lbl = load_label_trainids(r.label)
        assert img.size[::-1] == lbl.shape, (r.image, img.size, lbl.shape)

        cm = confusion(lbl, predict(img, processor, model, device), lut)
        cm_total += cm

        inter, union, gt, iou = class_stats(cm)
        per_image.append(dict(
            image=os.path.basename(r.image), city=r.city, valid_px=int(cm.sum()),
            pixel_acc=inter.sum() / max(cm.sum(), 1),
            miou=np.nanmean(iou) if np.isfinite(iou).any() else np.nan))
        if i % 25 == 0 or i == len(df):
            print(f"  {i}/{len(df)}  {time.time() - t0:.0f}s")

    inter, union, gt, iou = class_stats(cm_total)
    rows = [dict(class_id=c, name=CS_NAMES[c], intersection=int(inter[c]), union=int(union[c]),
                 gt_pixels=int(gt[c]), iou=iou[c]) for c in range(NC)]

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    pd.DataFrame(per_image).to_csv(args.out.replace(".csv", "_per_image.csv"), index=False)
    np.save(args.out.replace(".csv", "_confusion.npy"), cm_total)

    miou = np.nanmean(iou)          # classes with union == 0 (excluded) are NaN and skipped
    pix_acc = inter.sum() / cm_total.sum()
    n_scored = int(np.isfinite(iou).sum())
    print(f"\nmIoU over {n_scored} classes: {miou:.4f}   pixel accuracy: {pix_acc:.4f}")
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    if pix_acc < 0.2:
        print("\nWARNING: pixel accuracy < 0.2 -> mapping or labels are probably misaligned")


if __name__ == "__main__":
    main()