# Per-model day vs night comparison, with configurable sorting and a top-N limit.
# Usage (from repo root):
#   python src/nighttime/compare.py --model large
#   python src/nighttime/compare.py --model hybrid --sort rel_drop --top 5
#   python src/nighttime/compare.py --model upernet --sort night_iou --ascending --top 8
#   python src/nighttime/compare.py --model large --sort drop --top 6 --min-night-px 100000
import argparse
import numpy as np, pandas as pd
import matplotlib.pyplot as plt

MODEL_LABEL = {"large": "DPT-Large", "hybrid": "DPT-Hybrid", "upernet": "UperNet ConvNeXt-S"}
DAY_COLOR, NIGHT_COLOR = "#F2B134", "#1F2A5A"

# CLI name -> (column, default is descending?, description for the chart title)
SORTS = {
    "drop":        ("drop",        True,  "absolute drop (day - night IoU)"),
    "rel_drop":    ("rel_drop",    True,  "relative drop (fraction of day IoU lost)"),
    "day_iou":     ("day_iou",     True,  "day IoU"),
    "night_iou":   ("night_iou",   True,  "night IoU"),
    "night_px":    ("night_gt_px", True,  "night ground-truth pixels"),
    "day_px":      ("day_gt_px",   True,  "day ground-truth pixels"),
    "name":        ("name",        False, "class name"),
}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="large")
    ap.add_argument("--sort", choices=list(SORTS), default="drop",
                    help="how to order the table and chart")
    ap.add_argument("--ascending", action="store_true",
                    help="reverse the default order (e.g. smallest drop first, lowest night IoU first)")
    ap.add_argument("--top", type=int, default=None,
                    help="show only the first N classes after sorting (mIoU is still over all classes)")
    ap.add_argument("--min-night-px", type=int, default=0,
                    help="hide classes with fewer night ground-truth pixels (rare classes are noisy)")
    ap.add_argument("--worst-images", type=int, default=8, help="how many worst night images to list")
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()
    m = args.model

    n = pd.read_csv(f"outputs/night_results_{m}.csv")
    d = pd.read_csv(f"outputs/day_results_{m}.csv")
    df = d[["class_id", "name", "iou", "gt_pixels"]].merge(
        n[["class_id", "iou", "gt_pixels"]], on="class_id", suffixes=("_day", "_night"))
    df = df.rename(columns={"iou_day": "day_iou", "iou_night": "night_iou",
                            "gt_pixels_day": "day_gt_px", "gt_pixels_night": "night_gt_px"})

    both = df.dropna(subset=["day_iou", "night_iou"]).copy()   # classes scored in BOTH sets
    both["drop"] = both.day_iou - both.night_iou
    both["rel_drop"] = both["drop"] / both.day_iou

    # headline numbers use ALL compared classes, regardless of --top / --min-night-px
    def pix_acc(split):
        cm = np.load(f"outputs/{split}_results_{m}_confusion.npy")
        return np.trace(cm[:, :19]) / cm.sum()

    print(f"model={m}   classes compared: {len(both)}  "
          f"(excluded: {sorted(set(df.name) - set(both.name))})")
    print(f"mIoU   day: {both.day_iou.mean():.4f}   night: {both.night_iou.mean():.4f}   "
          f"drop: {both.day_iou.mean() - both.night_iou.mean():.4f}")
    print(f"pixel accuracy (all valid px)   day: {pix_acc('day'):.4f}   night: {pix_acc('night'):.4f}\n")

    # sort, filter, limit (display only)
    col, default_desc, sort_desc = SORTS[args.sort]
    descending = default_desc != args.ascending                # --ascending flips the default
    shown = both[both.night_gt_px >= args.min_night_px].sort_values(col, ascending=not descending)
    hidden = len(both) - len(shown)
    if args.top:
        shown = shown.head(args.top)

    direction = "descending" if descending else "ascending"
    print(f"showing {len(shown)} of {len(both)} classes, sorted by {sort_desc}, {direction}"
          + (f"; {hidden} hidden by --min-night-px" if hidden else ""))
    print(shown[["name", "day_iou", "night_iou", "drop", "rel_drop", "day_gt_px", "night_gt_px"]]
          .to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    both.sort_values("drop", ascending=False).to_csv(f"outputs/day_vs_night_{m}.csv", index=False)  # full table, always

    # bar chart of the classes shown, in the order shown (same style as compare_models.py)
    x = np.arange(len(shown)); w = 0.38
    fig, ax = plt.subplots(figsize=(max(7, 0.9 * len(shown) + 3), 5))
    b1 = ax.bar(x - w / 2, shown.day_iou, w, label="day (Cityscapes)", color=DAY_COLOR, edgecolor="#8A6410", linewidth=0.8)
    b2 = ax.bar(x + w / 2, shown.night_iou, w, label="night (NightCity)", color=NIGHT_COLOR, edgecolor="black", linewidth=0.8)
    for bars in (b1, b2):
        ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=9)
    for xi, dv, hi in zip(x, shown["drop"].values, np.maximum(shown.day_iou.values, shown.night_iou.values)):
        ax.text(xi, hi + 0.1, f"drop {dv:.3f}", ha="center", fontsize=9, color="dimgray")
    ax.set_xticks(x); ax.set_xticklabels(shown.name, rotation=45, ha="right")
    ax.set_ylabel("IoU")
    ax.set_ylim(0, 1.0)
    top_txt = f"top {len(shown)}, " if args.top else ""
    ax.set_title(f"{MODEL_LABEL.get(m, m)}: per-class IoU, day vs night\n({top_txt}sorted by {sort_desc}, {direction})", fontsize=11)
    ax.legend(loc="upper right")
    plt.tight_layout()
    suffix = f"_{args.sort}" + (f"_top{args.top}" if args.top else "")
    plt.savefig(f"outputs/day_vs_night_{m}{suffix}.png", dpi=150)

if __name__ == "__main__":
    main()