# Which classes drop most at night, and do the models agree?
# Usage (from repo root): python src/nighttime/compare_drops.py --k 5
#                         python src/nighttime/compare_drops.py --k 5 --metric rel --min-night-px 100000
import os, argparse, itertools
import numpy as np, pandas as pd
import matplotlib.pyplot as plt

LABEL = {"upernet": "UperNet ConvNeXt-S", "hybrid": "DPT-Hybrid", "large": "DPT-Large"}
COLOR = {"upernet": "#2A9D8F", "hybrid": "#E9A23B", "large": "#7B4B94"}

def load(model):
    d = pd.read_csv(f"outputs/day_results_{model}.csv").set_index("name")
    n = pd.read_csv(f"outputs/night_results_{model}.csv").set_index("name")
    df = pd.DataFrame({"day": d.iou, "night": n.iou, "night_px": n.gt_pixels}).dropna(subset=["day", "night"])
    df["drop"] = df.day - df.night
    df["rel_drop"] = df["drop"] / df.day
    return df

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["upernet", "hybrid", "large"])
    ap.add_argument("--k", type=int, default=5, help="top-k classes by drop, per model")
    ap.add_argument("--metric", choices=["abs", "rel"], default="abs",
                    help="abs = day IoU - night IoU; rel = that divided by day IoU")
    ap.add_argument("--min-night-px", type=int, default=0,
                    help="ignore classes with fewer night ground-truth pixels (rare classes are noisy)")
    ap.add_argument("--out", default="outputs/top_drops.png")
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()
    col = "drop" if args.metric == "abs" else "rel_drop"

    res = {m: load(m) for m in args.models if os.path.exists(f"outputs/night_results_{m}.csv")
           and os.path.exists(f"outputs/day_results_{m}.csv")}
    models = list(res)
    # same class set for every model, optionally dropping low-support classes
    common = set.intersection(*[set(r.index) for r in res.values()])
    if args.min_night_px:
        common = {c for c in common if all(res[m].loc[c, "night_px"] >= args.min_night_px for m in models)}
    print(f"{len(common)} classes compared; metric={args.metric}; min night px={args.min_night_px}")
    res = {m: r.loc[sorted(common)] for m, r in res.items()}

    # 1. top-k per model
    top = {m: res[m][col].nlargest(args.k) for m in models}
    print(f"\n== top {args.k} drops per model ({'day - night IoU' if col == 'drop' else 'relative to day IoU'}) ==")
    for m in models:
        print(f"{LABEL.get(m, m)}:")
        for rank, (c, v) in enumerate(top[m].items(), 1):
            print(f"   {rank}. {c:14s} {v:6.3f}   (day {res[m].loc[c, 'day']:.3f} -> night {res[m].loc[c, 'night']:.3f})")

    # 2. overlap
    sets = {m: set(top[m].index) for m in models}
    print(f"\n== overlap of top-{args.k} sets ==")
    print("in ALL models:", sorted(set.intersection(*sets.values())))
    for a, b in itertools.combinations(models, 2):
        shared = sets[a] & sets[b]
        print(f"{LABEL.get(a, a)} & {LABEL.get(b, b)}: {len(shared)} shared "
              f"(Jaccard {len(shared) / len(sets[a] | sets[b]):.2f}) {sorted(shared)}")
    for m in models:
        only = sets[m] - set.union(*[sets[o] for o in models if o != m])
        print(f"only in {LABEL.get(m, m)}'s top-{args.k}: {sorted(only)}")

    # 3. drop of every model on the union of classes, sorted by mean drop
    union = sorted(set.union(*sets.values()))
    table = pd.DataFrame({m: res[m].loc[union, col] for m in models})
    table["mean"] = table.mean(axis=1)
    table = table.sort_values("mean", ascending=False)
    table["largest_drop_in"] = table[models].idxmax(axis=1).map(lambda m: LABEL.get(m, m))
    print(f"\n== {col} for every class in any model's top-{args.k} (sorted by mean) ==")
    print(table.to_string(float_format=lambda x: f"{x:.3f}"))
    table.to_csv(args.out.replace(".png", ".csv"))

    # chart: grouped bars; '*' marks classes that are in that model's top-k
    x = np.arange(len(table)); w = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(1.2 * len(table) + 4, 5))
    for i, m in enumerate(models):
        bars = ax.bar(x + (i - (len(models) - 1) / 2) * w, table[m], w, label=LABEL.get(m, m),
                      color=COLOR.get(m), edgecolor="black", linewidth=0.6)
        for xi, cname in zip(x, table.index):
            if cname in sets[m]:
                ax.text(xi + (i - (len(models) - 1) / 2) * w, table.loc[cname, m] + 0.01, "*",
                        ha="center", fontsize=12)
    ax.set_xticks(x); ax.set_xticklabels(table.index, rotation=30, ha="right")
    ax.set_ylabel("IoU drop (day - night)" if col == "drop" else "relative IoU drop")
    ax.set_title(f"Classes in any model's top-{args.k} drops   (* = in that model's top {args.k})")
    ax.legend()
    plt.tight_layout(); plt.savefig(args.out, dpi=150)
    if not args.no_show:
        plt.show()

if __name__ == "__main__":
    main()