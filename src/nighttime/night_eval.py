# Night/day eval: run DPT on a sampled set, score with the ADE20K -> Cityscapes lookup.
# Usage (from repo root):
#   python src/nighttime/night_eval.py --model large --limit 10
#   python src/nighttime/night_eval.py --model large
#   python src/nighttime/night_eval.py --model hybrid --csv outputs/day_sample.csv
import os, sys, time, argparse
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))   # repo root: the folder that contains src/
sys.path.insert(0, ROOT)   # so `src.` imports resolve
sys.path.insert(0, HERE)   # so night_map / night_data resolve

from night_map import build_lut, CS_NAMES
from night_data import load_label_trainids

NC = 19  # Cityscapes eval classes; column NC in the confusion matrix = "no mapped prediction"


def get_predictor(name):
    if name == "large":
        from src.dpt import load_dpt, predict
        processor, model, device = load_dpt()
        return (lambda img: predict(img, processor, model, device)), device
    if name == "upernet":
        from src.upernet import load_upernet, predict_upernet      # <- adjust to wherever the file lives
        processor, model, device = load_upernet()
        return (lambda img: predict_upernet(img, processor, model, device)), device
    from src.dpt_hybrid import load_hybrid, predict_hybrid
    model, device = load_hybrid()
    return (lambda img: predict_hybrid(img, model, device)), device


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
    ap.add_argument("--model", choices=["large", "hybrid", "upernet"], default="large")
    ap.add_argument("--out", default=None,
                    help="default: outputs/<set>_results_<model>.csv, e.g. outputs/night_results_large.csv")
    ap.add_argument("--limit", type=int, default=None, help="first N images only (sanity test)")
    ap.add_argument("--save-preds", default=None, help="dir to save raw ADE prediction maps (for qualitative figures)")
    args = ap.parse_args()

    tag = os.path.basename(args.csv).replace("_sample.csv", "")
    out = args.out or f"outputs/{tag}_results_{args.model}.csv"

    df = pd.read_csv(args.csv)
    if args.limit:
        df = df.head(args.limit)

    lut, unmapped = build_lut(verbose=False)
    run, device = get_predictor(args.model)
    print(f"model={args.model} device={device} images={len(df)} "
          f"no-ADE-match classes={[CS_NAMES[t] for t in unmapped]}")
    if args.save_preds:
        os.makedirs(args.save_preds, exist_ok=True)

    cm_total = np.zeros((NC, NC + 1), dtype=np.int64)
    per_image = []
    for r in tqdm(df.itertuples(), total=len(df)):
        img = Image.open(r.image).convert("RGB")
        lbl = load_label_trainids(r.label)
        assert img.size[::-1] == lbl.shape, (r.image, img.size, lbl.shape)

        pred = run(img)
        assert pred.shape == lbl.shape, (pred.shape, lbl.shape)

        cm = confusion(lbl, pred, lut)
        cm_total += cm

        inter, union, gt, iou = class_stats(cm)
        per_image.append(dict(
            image=os.path.basename(r.image), city=r.city, model=args.model,
            valid_px=int(cm.sum()),
            pixel_acc=inter.sum() / max(cm.sum(), 1),
            miou=np.nanmean(iou) if np.isfinite(iou).any() else np.nan))
        if args.save_preds:
            stem = os.path.splitext(os.path.basename(r.image))[0]
            Image.fromarray(pred.astype(np.uint8)).save(f"{args.save_preds}/{stem}.png")

    inter, union, gt, iou = class_stats(cm_total)
    rows = [dict(class_id=c, name=CS_NAMES[c], model=args.model, intersection=int(inter[c]),
                 union=int(union[c]), gt_pixels=int(gt[c]), iou=iou[c]) for c in range(NC)]

    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    pd.DataFrame(per_image).to_csv(out.replace(".csv", "_per_image.csv"), index=False)
    np.save(out.replace(".csv", "_confusion.npy"), cm_total)

    miou = np.nanmean(iou)          # classes with union == 0 (excluded) are NaN and skipped
    pix_acc = inter.sum() / cm_total.sum()
    n_scored = int(np.isfinite(iou).sum())
    print(f"\nsaved {out}")
    print(f"mIoU over {n_scored} classes: {miou:.4f}   pixel accuracy: {pix_acc:.4f}")
    print(pd.DataFrame(rows).drop(columns="model").to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    if pix_acc < 0.2:
        print("\nWARNING: pixel accuracy < 0.2 -> mapping or labels are probably misaligned")


if __name__ == "__main__":
    main()