# Qualitative figure: image | ground truth | prediction per model, for a small fixed subset.
# Usage (from repo root): python src/nighttime/qualitative.py --split night
#                         python src/nighttime/qualitative.py --split day
import os, sys, argparse
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from night_map import build_lut, CS_NAMES
from night_data import load_label_trainids

LABEL = {"large": "DPT-Large", "hybrid": "DPT-Hybrid", "upernet": "UperNet ConvNeXt-S"}

# Standard Cityscapes colors for the 19 eval classes; 255 (ignored / no mapped class) = dark gray
COLORS = [(128,64,128),(244,35,232),(70,70,70),(102,102,156),(190,153,153),(153,153,153),
          (250,170,30),(220,220,0),(107,142,35),(152,251,152),(70,130,180),(220,20,60),
          (255,0,0),(0,0,142),(0,0,70),(0,60,100),(0,80,100),(0,0,230),(119,11,32)]
PALETTE = np.full((256, 3), 40, dtype=np.uint8)
PALETTE[:19] = COLORS

def pick(per, metric, n_worst, n_gap, n_random, seed):
    acc = pd.DataFrame({m: d[metric] for m, d in per.items()}).dropna()
    valid = pd.DataFrame({m: d.valid_px for m, d in per.items()}).loc[acc.index].min(axis=1)
    acc = acc[valid > 0.5 * valid.median()]                    # skip images with mostly-ignored labels
    mean_acc, gap = acc.mean(axis=1), acc.max(axis=1) - acc.min(axis=1)
    reason = {}
    for n in mean_acc.nsmallest(n_worst).index:
        reason[n] = f"worst (lowest mean {metric})"
    for n in gap.drop(list(reason)).nlargest(n_gap).index:
        reason[n] = "largest model disagreement"
    pool = [n for n in acc.index if n not in reason]
    for n in np.random.RandomState(seed).choice(pool, n_random, replace=False):
        reason[n] = f"random (seed {seed})"
    return reason, acc

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["night", "day"], required=True)
    ap.add_argument("--models", nargs="+", default=["upernet", "hybrid", "large"])
    ap.add_argument("--n-worst", type=int, default=2)
    ap.add_argument("--n-gap", type=int, default=2)
    ap.add_argument("--n-random", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--metric", choices=["miou", "pixel_acc"], default="miou")
    args = ap.parse_args()
    s = args.split

    sample = pd.read_csv(f"outputs/{s}_sample.csv")
    sample["name"] = sample.image.map(os.path.basename)
    sample = sample.set_index("name")
    per = {m: pd.read_csv(f"outputs/{s}_results_{m}_per_image.csv").set_index("image") for m in args.models}
    reason, acc = pick(per, args.metric, args.n_worst, args.n_gap, args.n_random, args.seed)

    out = pd.DataFrame({"image": list(reason), "city": [sample.loc[n, "city"] for n in reason],
                        "why": list(reason.values())})
    for m in args.models:
        out[f"{args.metric}_{m}"] = [acc.loc[n, m] for n in reason]
    out.to_csv(f"outputs/qual_subset_{s}.csv", index=False)
    print(out.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    lut, _ = build_lut(verbose=False)
    ncol = 2 + len(args.models)

    # size the figure from its parts, so the legend gets its own strip below the images
    row_h, legend_h = 2.2, 1.0                                   # inches
    fig_h = row_h * len(reason) + legend_h
    fig, ax = plt.subplots(len(reason), ncol, figsize=(3.3 * ncol, fig_h), squeeze=False)

    heads = ["image", "ground truth"] + [LABEL.get(m, m) for m in args.models]
    for i, name in enumerate(reason):
        r = sample.loc[name]
        stem = os.path.splitext(name)[0]
        panels = [np.array(Image.open(r.image).convert("RGB")),
                  PALETTE[load_label_trainids(r.label)]]
        for m in args.models:
            ade = np.array(Image.open(f"outputs/preds_{s}_{m}/{stem}.png"))
            panels.append(PALETTE[lut[ade]])                    # ADE id -> trainId -> color
        for j, p in enumerate(panels):
            ax[i, j].imshow(p); ax[i, j].axis("off")
            if i == 0:
                ax[i, j].set_title(heads[j], fontsize=11)
        ax[i, 0].text(4, 500, f"{r.city}", color="white", fontsize=8, va="bottom",
                      bbox=dict(facecolor="black", alpha=0.5, pad=1, lw=0))

    # legend in its own strip at the bottom
    handles = [plt.Rectangle((0, 0), 1, 1, color=np.array(c) / 255) for c in COLORS] + \
              [plt.Rectangle((0, 0), 1, 1, color=np.array([40, 40, 40]) / 255)]
    fig.legend(handles, CS_NAMES + ["ignored / no Cityscapes class"], loc="lower center",
               bbox_to_anchor=(0.5, 0.0), ncol=7, fontsize=9, frameon=False,
               columnspacing=1.8, handlelength=1.4)
    fig.tight_layout(rect=(0, legend_h / fig_h, 1, 1), h_pad=1.0, w_pad=0.6)
    plt.savefig(f"outputs/qual_{s}.png", dpi=150, bbox_inches="tight")
    plt.show()

if __name__ == "__main__":
    main()