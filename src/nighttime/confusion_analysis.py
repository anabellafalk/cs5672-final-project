# What do the hard classes get predicted as, day vs night?
# Usage (from repo root): python src/nighttime/confusion_analysis.py
#                         python src/nighttime/confusion_analysis.py --classes vegetation terrain bus --top 4
import argparse
import numpy as np, pandas as pd
import matplotlib.pyplot as plt

CS_NAMES = ["road","sidewalk","building","wall","fence","pole","traffic light","traffic sign",
            "vegetation","terrain","sky","person","rider","car","truck","bus","train","motorcycle","bicycle"]
COLORS = [(128,64,128),(244,35,232),(70,70,70),(102,102,156),(190,153,153),(153,153,153),
          (250,170,30),(220,220,0),(107,142,35),(152,251,152),(70,130,180),(220,20,60),
          (255,0,0),(0,0,142),(0,0,70),(0,60,100),(0,80,100),(0,0,230),(119,11,32)]
LABEL = {"upernet": "UperNet ConvNeXt-S", "hybrid": "DPT-Hybrid", "large": "DPT-Large"}
UNMAPPED = "unmapped (no Cityscapes class)"

def destinations(cm, c):
    """Fraction of class c's ground-truth pixels predicted as each class (last entry = unmapped)."""
    row = cm[c].astype(float)
    return pd.Series(row / row.sum(), index=CS_NAMES + [UNMAPPED])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["upernet", "hybrid", "large"])
    ap.add_argument("--classes", nargs="+", default=["vegetation", "terrain", "sidewalk", "bus"])
    ap.add_argument("--top", type=int, default=3, help="number of wrong destinations to show per class")
    ap.add_argument("--out", default="outputs/confusion_destinations.png")
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()

    cms = {(m, s): np.load(f"outputs/{s}_results_{m}_confusion.npy")
           for m in args.models for s in ("day", "night")}

    # ---- table: where do the pixels go? ----
    rows = []
    for m in args.models:
        for cname in args.classes:
            c = CS_NAMES.index(cname)
            day, night = destinations(cms[(m, "day")], c), destinations(cms[(m, "night")], c)
            wrong = night.drop(cname).sort_values(ascending=False)
            print(f"\n{LABEL.get(m, m)} | {cname}   "
                  f"correct: day {day[cname]:.1%} -> night {night[cname]:.1%}   "
                  f"(night pixels: {int(cms[(m, 'night')][c].sum()):,})")
            for dest in wrong.index[:args.top]:
                print(f"     becomes {dest:32s} day {day[dest]:6.1%}   night {night[dest]:6.1%}   change {night[dest] - day[dest]:+6.1%}")
            for dest in wrong.index:
                rows.append(dict(model=m, true_class=cname, predicted_as=dest,
                                 day=day[dest], night=night[dest], change=night[dest] - day[dest]))
    pd.DataFrame(rows).to_csv("outputs/confusion_destinations.csv", index=False)

    # ---- chart: stacked bars (day on top, night below) per class and model ----
    fig, ax = plt.subplots(len(args.classes), len(args.models), squeeze=False,
                           figsize=(5.2 * len(args.models), 1.6 * len(args.classes) + 1.2))
    for i, cname in enumerate(args.classes):
        c = CS_NAMES.index(cname)
        for j, m in enumerate(args.models):
            night = destinations(cms[(m, "night")], c)
            order = [cname] + list(night.drop([cname, UNMAPPED]).sort_values(ascending=False).index[:args.top])
            a = ax[i, j]
            for y, split in ((1, "day"), (0, "night")):
                d = destinations(cms[(m, split)], c)
                left = 0.0
                segs = [(n, d[n], np.array(COLORS[CS_NAMES.index(n)]) / 255) for n in order]
                segs.append(("other", 1 - sum(d[n] for n in order) - d[UNMAPPED], (0.85, 0.85, 0.85)))
                segs.append(("unmapped", d[UNMAPPED], (0.99, 0.99, 0.99)))
                for n, w, col in segs:
                    a.barh(y, w, left=left, color=col, edgecolor="black", linewidth=0.5,
                           hatch="//" if n == "unmapped" else None)
                    if w >= 0.08:
                        lum = 0.3 * col[0] + 0.59 * col[1] + 0.11 * col[2]
                        a.text(left + w / 2, y, f"{n}\n{w:.0%}", ha="center", va="center", fontsize=7,
                               color="white" if lum < 0.5 else "black")
                    left += w
            a.set_xlim(0, 1); a.set_yticks([0, 1]); a.set_yticklabels(["night", "day"], fontsize=9)
            a.set_xticks([0, .5, 1]); a.set_xticklabels(["0%", "50%", "100%"], fontsize=8)
            if i == 0:
                a.set_title(LABEL.get(m, m), fontsize=11)
            if j == 0:
                a.set_ylabel(f"true: {cname}", fontsize=10, fontweight="bold")
    fig.suptitle("What each ground-truth class is predicted as (share of its pixels; hatched = unmapped ADE class)",
                 fontsize=11)
    plt.tight_layout(rect=(0, 0, 1, 0.96))
    plt.savefig(args.out, dpi=150)
    if not args.no_show:
        plt.show()

if __name__ == "__main__":
    main()