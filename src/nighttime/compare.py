import sys, argparse
import numpy as np, pandas as pd
import matplotlib.pyplot as plt

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="large")
    args = ap.parse_args()
    m = args.model

    n = pd.read_csv(f"outputs/night_results_{m}.csv")
    d = pd.read_csv(f"outputs/day_results_{m}.csv")
    df = d[["class_id", "name", "iou", "gt_pixels"]].merge(
        n[["class_id", "iou", "gt_pixels"]], on="class_id", suffixes=("_day", "_night"))
    df = df.rename(columns={"iou_day": "day_iou", "iou_night": "night_iou",
                            "gt_pixels_day": "day_gt_px", "gt_pixels_night": "night_gt_px"})

    both = df.dropna(subset=["day_iou", "night_iou"])          # classes scored in BOTH sets
    both = both.assign(drop=both.day_iou - both.night_iou).sort_values("drop", ascending=False)

    # pixel accuracy from the saved confusion matrices
    def pix_acc(split):
        cm = np.load(f"outputs/{split}_results_{m}_confusion.npy")
        return np.trace(cm[:, :19]) / cm.sum()

    print(f"model={m}   classes compared: {len(both)}  "
          f"(excluded: {sorted(set(df.name) - set(both.name))})")
    print(f"mIoU   day: {both.day_iou.mean():.4f}   night: {both.night_iou.mean():.4f}   "
          f"drop: {both.day_iou.mean() - both.night_iou.mean():.4f}")
    print(f"pixel accuracy (all valid px)   day: {pix_acc('day'):.4f}   night: {pix_acc('night'):.4f}\n")
    print(both[["name", "day_iou", "night_iou", "drop", "day_gt_px", "night_gt_px"]]
          .to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    both.to_csv(f"outputs/day_vs_night_{m}.csv", index=False)

    # bar chart, sorted by drop (largest first)
    x = np.arange(len(both)); w = 0.4
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x - w / 2, both.day_iou, w, label="day (Cityscapes)")
    ax.bar(x + w / 2, both.night_iou, w, label="night (NightCity)")
    ax.set_xticks(x); ax.set_xticklabels(both.name, rotation=45, ha="right")
    ax.set_ylabel("IoU"); ax.set_title(f"DPT-{m}: per-class IoU, day vs night (sorted by drop)")
    ax.legend(); plt.tight_layout()
    plt.savefig(f"outputs/day_vs_night_{m}.png", dpi=150); plt.show()

    # worst night images by pixel accuracy (candidates for qualitative figures)
    pi = pd.read_csv(f"outputs/night_results_{m}_per_image.csv")
    pi = pi[pi.valid_px > 0.5 * pi.valid_px.median()]          # skip images with mostly-ignored labels
    print("\nworst night images by pixel accuracy:")
    print(pi.sort_values("pixel_acc").head(8)[["image", "city", "pixel_acc", "miou"]]
          .to_string(index=False, float_format=lambda x: f"{x:.3f}"))

if __name__ == "__main__":
    main()