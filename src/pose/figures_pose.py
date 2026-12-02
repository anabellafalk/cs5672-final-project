# Experiment 2 figures for the presentation.
# Usage: python -m src.pose.figures_pose ROOT [--out DIR] [--no-models] [--charts-only]
#   --charts-only needs only the results CSVs (ROOT is ignored; pass any folder, e.g. .)
#   ROOT = folder with the scene images/ and masks/ (e.g. /kaggle/input)
# Makes (in --out):
#   views.png         one sofa from all 5 angles (dataset slide)
#   front_check.png   a few sofas/chairs at every angle (to see which angle is the front)
#   iou_by_angle.png  target IoU by angle for the 3 models, 95% CI error bars
#   found_rate.png    strict vs lenient "found it" rate for seating (DPT-Large)
#   sofa_by_angle.png sofa target IoU by angle, front/back labelled
#   hard_objects.png  lamp and stool IoU for the 3 models
#   examples.png      image | ground truth | 3 models on chosen cases (runs the models; needs GPU)
import argparse, gc, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from PIL import Image
from src.pose.eval_pose import index_files, gt_offset, get_predictor
from src.pose.analyze_pose import boot_ci, SEATING_TYPES, SEATING_CLASSES

MODELS = {"large": "DPT-Large", "hybrid": "DPT-Hybrid", "upernet": "UperNet (CNN)"}
COLORS = {"large": "#257de0", "hybrid": "#f47230", "upernet": "#6a4ce2"}   # validated categorical slots
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
OVER = {"correct": "#0aac23", "extra": "#ec4647", "missed": "#f2a600"}
ANGLES = [0, 72, 144, 216, 288]
TYPE_NAMES = {"STOOL_SEATING": "Stool", "CHAIR": "Chair", "SOFA": "Sofa", "OTTOMAN": "Ottoman",
              "BED": "Bed", "LAMP": "Lamp", "TABLE": "Table"}

def style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=INK2, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)

def title(fig, text, sub):
    fig.text(0.02, 0.97, text, fontsize=14, weight="bold", color=INK, va="top")
    fig.text(0.02, 0.97 - 0.32 / fig.get_figheight(), sub, fontsize=10, color=INK2, va="top")

def load_results():
    res = {}
    for m in MODELS:
        d = pd.read_csv(f"outputs/pose_results_{m}.csv")
        d["file"] = d.file.astype(str).map(lambda f: os.path.splitext(f)[0])
        res[m] = d
    return res

def iou_by_angle(res, out):
    fig, ax = plt.subplots(figsize=(8, 4.6))
    fig.subplots_adjust(top=0.76, left=0.08, right=0.80, bottom=0.12)
    ends = []
    for i, (m, name) in enumerate(MODELS.items()):
        piv = res[m].pivot_table(index="scene", columns="angle_deg", values="target_iou")
        stats = [boot_ci(piv[a]) for a in ANGLES]
        x = np.array(ANGLES) + (i - 1) * 5                 # small offset so error bars don't overlap
        mean = [s[0] for s in stats]
        err = [[s[0] - s[1] for s in stats], [s[2] - s[0] for s in stats]]
        ax.errorbar(x, mean, yerr=err, color=COLORS[m], lw=2, marker="o", ms=7,
                    mec="white", mew=1.5, elinewidth=1.2, capsize=0, label=name)
        ends.append([mean[-1], name, x[-1]])
    ends.sort()                                            # nudge end labels apart so they don't collide
    for j in range(1, len(ends)):
        ends[j][0] = max(ends[j][0], ends[j - 1][0] + 0.035)
    for y, name, xe in ends:
        ax.text(300, y, name, color=INK, fontsize=10, va="center")
    ax.set_xticks(ANGLES, [f"{a}°" for a in ANGLES])
    ax.set_xlim(-15, 298)
    ax.set_ylim(0, 0.6)
    ax.set_xlabel("Camera angle around the object", color=INK2)
    ax.set_ylabel("Target IoU", color=INK2)
    style(ax)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, ncol=3, fontsize=9, labelcolor=INK)
    title(fig, "Viewpoint barely changes target segmentation",
          "Mean target IoU over 200 objects at each angle, 95% bootstrap CI; Friedman p ≥ 0.13 for all models")
    fig.savefig(f"{out}/iou_by_angle.png", dpi=200); plt.close(fig)

def found_rate(res, out):
    d = res["large"].copy()
    d["top"] = d.top_pred_name.fillna("").str.strip().str.lower()
    d["truth"] = d.ade_class.str.strip().str.lower()
    d = d[d.abo_type.isin(SEATING_TYPES)]
    d["strict"] = d.top == d.truth
    d["lenient"] = d.top.isin(SEATING_CLASSES)
    strict = d.groupby("abo_type").strict.mean()
    lenient = d.groupby("abo_type").lenient.mean()
    order = strict.sort_values().index
    x = np.arange(len(order)); w = 0.36
    fig, ax = plt.subplots(figsize=(8, 4.6))
    fig.subplots_adjust(top=0.76, left=0.08, right=0.97, bottom=0.12)
    for off, vals, lab, col in [(-w / 2 - 0.01, strict, "Exact class", "#257de0"),
                                (w / 2 + 0.01, lenient, "Any seating class", "#f47230")]:
        bars = ax.bar(x + off, vals[order], w, color=col, label=lab)
        for b, v in zip(bars, vals[order]):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.0%}", ha="center",
                    fontsize=9, color=INK)
    ax.set_xticks(x, [TYPE_NAMES[t] for t in order])
    ax.set_ylim(0, 1.08)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_ylabel("Images where the target's main label is…", color=INK2)
    style(ax)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, ncol=2, fontsize=9, labelcolor=INK)
    title(fig, "DPT finds seating, but often picks the neighbouring class",
          "DPT-Large, 5 views × ~29 objects per type; most common predicted class on the target's pixels")
    fig.savefig(f"{out}/found_rate.png", dpi=200); plt.close(fig)

def type_by_angle(res, out, abo_type="SOFA"):
    """One object type: target IoU by angle for the 3 models (front/back labelled)."""
    fig, ax = plt.subplots(figsize=(8, 4.6))
    fig.subplots_adjust(top=0.76, left=0.08, right=0.80, bottom=0.12)
    ends = []
    for i, (m, name) in enumerate(MODELS.items()):
        piv = res[m][res[m].abo_type == abo_type].pivot_table(index="scene", columns="angle_deg",
                                                              values="target_iou")
        stats = [boot_ci(piv[a]) for a in ANGLES]
        x = np.array(ANGLES) + (i - 1) * 5
        mean = [st[0] for st in stats]
        err = [[st[0] - st[1] for st in stats], [st[2] - st[0] for st in stats]]
        ax.errorbar(x, mean, yerr=err, color=COLORS[m], lw=2, marker="o", ms=7,
                    mec="white", mew=1.5, elinewidth=1.2, capsize=0, label=name)
        ends.append([mean[-1], name])
    ends.sort()
    for j in range(1, len(ends)):
        ends[j][0] = max(ends[j][0], ends[j - 1][0] + 0.055)
    for yv, name in ends:
        ax.text(300, yv, name, color=INK, fontsize=10, va="center")
    ax.set_xticks(ANGLES, ["0°\nfront", "72°", "144°\nback", "216°\nback", "288°"])
    ax.set_xlim(-15, 298)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Target IoU", color=INK2)
    style(ax)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, ncol=3, fontsize=9, labelcolor=INK)
    n = res["large"][res["large"].abo_type == abo_type].scene.nunique()
    title(fig, f"{TYPE_NAMES[abo_type]}s seen from behind hurt the weaker models",
          f"Target IoU by camera angle, {n} {TYPE_NAMES[abo_type].lower()}s, 95% bootstrap CI")
    fig.savefig(f"{out}/{abo_type.lower()}_by_angle.png", dpi=200); plt.close(fig)

def hard_objects(res, out):
    """Lamp and stool target IoU for the 3 models (horizontal bars, direct labels)."""
    types = ["LAMP", "STOOL_SEATING"]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    fig.subplots_adjust(top=0.72, left=0.12, right=0.95, bottom=0.12)
    h, top = 0.26, 0
    for i, (m, name) in enumerate(MODELS.items()):
        vals = [res[m][res[m].abo_type == t].target_iou.mean() for t in types]
        ys = np.arange(len(types)) + (i - 1) * (h + 0.02)
        ax.barh(ys, vals, h, color=COLORS[m], label=name)
        top = max(top, max(vals))
        for yv, v in zip(ys, vals):
            ax.text(v + 0.005, yv, f"{v:.2f}", va="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(types)), [TYPE_NAMES[t] for t in types])
    ax.invert_yaxis()
    ax.set_xlim(0, top * 1.2)
    ax.set_xlabel("Target IoU", color=INK2)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=INK2, length=0)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, ncol=3, fontsize=9, labelcolor=INK)
    title(fig, "Thin lamps are hard for every model, hardest for DPT-Large",
          "Mean target IoU over all views; models with convolutional early layers do about 2× better on lamps")
    fig.savefig(f"{out}/hard_objects.png", dpi=200); plt.close(fig)

def pick_examples(res):
    L, U = res["large"], res["upernet"]
    key = ["scene", "angle_deg"]
    both = L[key + ["file", "abo_type", "target_frac", "target_iou", "top_pred_name"]].merge(
        U[key + ["target_iou"]], on=key, suffixes=("_L", "_U"))
    sofa = both[both.abo_type == "SOFA"]
    g = sofa.groupby("scene").agg(L_min=("target_iou_L", "min"), U_min=("target_iou_U", "min"))
    s = (g.L_min - g.U_min).idxmax()                      # Large steady, CNN drops the most
    ss = sofa[sofa.scene == s]
    picks = [ss.loc[ss.target_iou_U.idxmax()], ss.loc[ss.target_iou_U.idxmin()]]
    lamp = both[(both.abo_type == "LAMP") & (both.target_iou_L < 0.15)]
    if len(lamp):
        picks.append(lamp.loc[lamp.target_frac.idxmax()])
    stool = both[(both.abo_type == "STOOL_SEATING") & (both.top_pred_name.str.strip() == "chair")]
    if len(stool):
        picks.append(stool.loc[stool.target_frac.idxmax()])
    return [(p.file, f"{TYPE_NAMES[p.abo_type]}, {int(p.angle_deg)}°") for p in picks], s

def overlay(img, gt_t, pr_t=None):
    a = np.asarray(img, dtype=float) / 255
    out = a.copy()
    layers = [(gt_t, OVER["correct"])] if pr_t is None else [
        (gt_t & pr_t, OVER["correct"]), (pr_t & ~gt_t, OVER["extra"]), (gt_t & ~pr_t, OVER["missed"])]
    for mask, hexcol in layers:
        col = np.array([int(hexcol[i:i + 2], 16) / 255 for i in (1, 3, 5)])
        out[mask] = 0.35 * a[mask] + 0.65 * col
    return out

def examples(res, cases, imgs, masks, off, out):
    ref = res["large"].set_index("file")
    preds = {}
    for m in MODELS:                                       # one model in memory at a time
        run = get_predictor(m)
        preds[m] = {f: run(Image.open(imgs[f]).convert("RGB")) for f, _ in cases}
        del run; gc.collect()
        try:
            import torch; torch.cuda.empty_cache()
        except Exception:
            pass
    from transformers import AutoConfig
    from src.config import MODEL_NAME
    names = AutoConfig.from_pretrained(MODEL_NAME).id2label
    cols = ["Image", "Ground truth"] + list(MODELS.values())
    fig, axes = plt.subplots(len(cases), len(cols), figsize=(3.1 * len(cols), 2.55 * len(cases) + 0.9))
    axes = np.atleast_2d(axes)
    for r, (f, label) in enumerate(cases):
        img = Image.open(imgs[f]).convert("RGB")
        gt = np.array(Image.open(masks[f]))
        tval = int(ref.loc[f, "ade_class_id"]) + off
        t_gt = gt == tval
        panels = [(np.asarray(img), label), (overlay(img, t_gt), "")]
        for m, name in MODELS.items():
            p = preds[m][f]
            t_pr = p == (tval - 1)
            union = (t_gt | t_pr).sum()
            iou = (t_gt & t_pr).sum() / union if union else float("nan")
            vals, cnt = np.unique(p[t_gt], return_counts=True)
            called = names.get(int(vals[cnt.argmax()]), "?").strip() if t_gt.any() else "–"
            panels.append((overlay(img, t_gt, t_pr), f"IoU {iou:.2f} · called “{called}”"))
        for c, (im, sub) in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(cols[c], fontsize=11, color=INK, weight="bold", pad=6)
            ax.text(0.5, -0.06, sub, transform=ax.transAxes, ha="center", va="top",
                    fontsize=9, color=INK if c == 0 else INK2)
    fig.legend(handles=[Patch(color=OVER["correct"], label="target, correctly labelled"),
                        Patch(color=OVER["extra"], label="labelled as target, but isn't"),
                        Patch(color=OVER["missed"], label="target, missed")],
               loc="lower center", ncol=3, frameon=False, fontsize=10, labelcolor=INK)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.08, wspace=0.04, hspace=0.32)
    fig.savefig(f"{out}/examples.png", dpi=170); plt.close(fig)

def sheet(rows, imgs, path, heading):
    """rows: list of (row label, [file per angle])"""
    fig, axes = plt.subplots(len(rows), len(ANGLES), figsize=(2.6 * len(ANGLES), 2.05 * len(rows) + 0.5))
    axes = np.atleast_2d(axes)
    for r, (label, files) in enumerate(rows):
        for c, f in enumerate(files):
            ax = axes[r, c]
            ax.imshow(Image.open(imgs[f]).convert("RGB")); ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(f"{ANGLES[c]}°", fontsize=11, color=INK)
            if c == 0:
                ax.set_ylabel(label, fontsize=9, color=INK2)
    fig.suptitle(heading, fontsize=13, color=INK, weight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(path, dpi=150); plt.close(fig)

def views_by_scene(df, scene):
    d = df[df.scene == scene].sort_values("angle_deg")
    return list(d.file)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", default="/kaggle/working/pose_figures" if os.path.exists("/kaggle") else "outputs/pose_figures")
    ap.add_argument("--no-models", action="store_true", help="skip examples.png (no GPU needed)")
    ap.add_argument("--charts-only", action="store_true", help="only the CSV-based charts (no images needed)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    res = load_results()
    iou_by_angle(res, args.out)
    found_rate(res, args.out)
    type_by_angle(res, args.out, "SOFA")
    hard_objects(res, args.out)
    if args.charts_only:
        print("saved charts to", args.out)
        return
    imgs, masks = index_files(args.root)
    cases, sofa_scene = pick_examples(res)
    L = res["large"]

    sheet([(f"Sofa (scene {sofa_scene})", views_by_scene(L, sofa_scene))], imgs,
          f"{args.out}/views.png", "One object, five camera angles")
    rows = []
    for t in ["SOFA", "CHAIR", "BED"]:
        for s in sorted(L[L.abo_type == t].scene.unique())[:3]:
            rows.append((f"{TYPE_NAMES[t]} {s}", views_by_scene(L, s)))
    sheet(rows, imgs, f"{args.out}/front_check.png", "Which angle shows the front?")
    print("example cases:", cases)
    if not args.no_models:
        off = gt_offset(pd.read_csv("outputs/abo_scenes.csv").assign(
            file=lambda d: d.file.map(lambda f: os.path.splitext(str(f))[0])), masks)
        examples(res, cases, imgs, masks, off, args.out)
    print("saved figures to", args.out)

if __name__ == "__main__":
    main()