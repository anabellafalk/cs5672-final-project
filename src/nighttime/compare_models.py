# Grouped bar chart: mIoU day vs night for each model.
# Usage (from repo root): python src/nighttime/compare_models.py [--models large hybrid upernet]
import os, argparse
import numpy as np, pandas as pd
import matplotlib.pyplot as plt

LABEL = {"large": "DPT-Large", "hybrid": "DPT-Hybrid", "upernet": "UperNet\nConvNeXt-S"}
DAY_COLOR, NIGHT_COLOR = "#F2B134", "#1F2A5A"   # warm sunlight yellow, deep night navy

def load(model, split):
    path = f"outputs/{split}_results_{model}.csv"
    return pd.read_csv(path).set_index("name").iou if os.path.exists(path) else None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["upernet", "hybrid", "large"])
    ap.add_argument("--out", default="outputs/miou_day_vs_night.png")
    args = ap.parse_args()

    # keep only models that have BOTH a day and a night result file
    res = {}
    for m in args.models:
        d, n = load(m, "day"), load(m, "night")
        if d is None or n is None:
            print(f"skipping {m}: missing day or night results")
            continue
        res[m] = (d, n)
    assert res, "no models with both day and night results found in outputs/"

    # classes scored (non-NaN) in every model and both sets, so every bar is a mean over the same classes
    common = None
    for d, n in res.values():
        ok = set(d.dropna().index) & set(n.dropna().index)
        common = ok if common is None else common & ok
    common = sorted(common)
    print(f"mIoU averaged over {len(common)} classes common to all models and both sets:")
    print("  ", common)

    rows = []
    for m, (d, n) in res.items():
        day, night = d[common].mean(), n[common].mean()
        rows.append(dict(model=m, day_miou=day, night_miou=night, drop=day - night,
                         relative_drop=(day - night) / day))
    df = pd.DataFrame(rows)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    df.to_csv(args.out.replace(".png", ".csv"), index=False)

    # chart
    x = np.arange(len(df)); w = 0.38
    fig, ax = plt.subplots(figsize=(1.8 * len(df) + 3, 5))
    b1 = ax.bar(x - w / 2, df.day_miou, w, label="day (Cityscapes)", color=DAY_COLOR, edgecolor="#8A6410", linewidth=0.8)
    b2 = ax.bar(x + w / 2, df.night_miou, w, label="night (NightCity)", color=NIGHT_COLOR, edgecolor="black", linewidth=0.8)    
    for bars in (b1, b2):
        ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=9)
    for i, r in df.iterrows():
        ax.text(i, max(r.day_miou, r.night_miou) + 0.1, f"drop {r['drop']:.3f}",
                ha="center", fontsize=9, color="dimgray")
    ax.set_xticks(x); ax.set_xticklabels([LABEL.get(m, m) for m in df.model])
    ax.set_ylabel(f"mIoU ({len(common)} classes)")
    ax.set_ylim(0, 1.0)
    ax.set_title("Day vs night mIoU by model")
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(args.out, dpi=150)
    plt.show()

if __name__ == "__main__":
    main()