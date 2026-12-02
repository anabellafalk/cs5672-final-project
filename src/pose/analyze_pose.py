# Experiment 2 analysis: confidence intervals, viewpoint tests, model comparisons.
# Usage: python -m src.pose.analyze_pose     (reads outputs/pose_results_{model}.csv)
import os
import numpy as np, pandas as pd
from scipy.stats import friedmanchisquare

MODELS = {"large": "DPT-Large", "hybrid": "DPT-Hybrid", "upernet": "UperNet (CNN)"}
SEATING_TYPES = {"CHAIR", "SOFA", "STOOL_SEATING", "OTTOMAN"}
SEATING_CLASSES = {"chair", "armchair", "sofa", "seat", "stool", "ottoman", "bench", "swivel chair"}
OUT = "outputs/pose_analysis"
B = 2000                                   # bootstrap resamples
rng = np.random.default_rng(0)

def boot_ci(values):
    """Mean and 95% bootstrap CI, resampling objects (one value per object)."""
    x = np.asarray(values, dtype=float)
    x = x[~np.isnan(x)]
    means = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return x.mean(), lo, hi

def fmt(m, lo, hi):
    return f"{m:.3f} [{lo:.3f}, {hi:.3f}]"

def load():
    dfs = []
    for m in MODELS:
        path = f"outputs/pose_results_{m}.csv"
        if os.path.exists(path):
            dfs.append(pd.read_csv(path).assign(model=m))
        else:
            print("missing", path)
    df = pd.concat(dfs, ignore_index=True)
    df["top"] = df.top_pred_name.fillna("").str.strip().str.lower()
    df["truth"] = df.ade_class.str.strip().str.lower()
    df["found_strict"] = df.top == df.truth
    df["found_lenient"] = np.where(df.abo_type.isin(SEATING_TYPES),
                                   df.top.isin(SEATING_CLASSES), df.found_strict)
    return df

def main():
    os.makedirs(OUT, exist_ok=True)
    df = load()
    metrics = ["target_iou", "pixel_acc"]

    # 1. Overall, with CIs (average each object's 5 views first, so each object counts once)
    print("\n=== 1. Overall (mean [95% CI], over 200 objects) ===")
    rows = []
    for m, name in MODELS.items():
        per_obj = df[df.model == m].groupby("scene")[metrics].mean()
        row = {"model": name}
        for k in metrics:
            row[k] = fmt(*boot_ci(per_obj[k]))
        rows.append(row)
    t = pd.DataFrame(rows); print(t.to_string(index=False)); t.to_csv(f"{OUT}/overall.csv", index=False)

    # 2. Viewpoint: per-angle means with CIs + Friedman test (does angle matter?)
    print("\n=== 2. By viewpoint (mean [95% CI]); Friedman p < 0.05 means angle matters ===")
    rows = []
    for m, name in MODELS.items():
        d = df[df.model == m]
        for k in metrics:
            piv = d.pivot_table(index="scene", columns="angle_deg", values=k).dropna()
            p = friedmanchisquare(*[piv[c] for c in piv.columns]).pvalue
            row = {"model": name, "metric": k}
            for c in piv.columns:
                row[f"{int(c)}°"] = fmt(*boot_ci(piv[c]))
            row["spread (max-min)"] = round(piv.mean().max() - piv.mean().min(), 3)
            row["friedman_p"] = round(p, 4)
            rows.append(row)
    t = pd.DataFrame(rows); print(t.to_string(index=False)); t.to_csv(f"{OUT}/viewpoint.csv", index=False)

    # 3. Model vs model: paired difference on the same objects
    print("\n=== 3. Model differences (A - B, same objects; CI excluding 0 = real difference) ===")
    rows = []
    per = {m: df[df.model == m].groupby("scene")[metrics].mean() for m in MODELS}
    pairs = [("large", "hybrid"), ("large", "upernet"), ("hybrid", "upernet")]
    for a, b in pairs:
        joined = per[a].join(per[b], lsuffix="_a", rsuffix="_b", how="inner")
        row = {"A - B": f"{MODELS[a]} - {MODELS[b]}"}
        for k in metrics:
            row[k] = fmt(*boot_ci(joined[f"{k}_a"] - joined[f"{k}_b"]))
        rows.append(row)
    t = pd.DataFrame(rows); print(t.to_string(index=False)); t.to_csv(f"{OUT}/model_diffs.csv", index=False)

    # 4. Object type x angle (target IoU), one table per model
    print("\n=== 4. Target IoU by object type x angle ===")
    for m, name in MODELS.items():
        t = df[df.model == m].pivot_table(index="abo_type", columns="angle_deg",
                                          values="target_iou").round(3)
        t.columns = [f"{int(c)}°" for c in t.columns]
        print(f"\n-- {name} --\n{t.to_string()}")
        t.to_csv(f"{OUT}/type_x_angle_{m}.csv")

    # 5. Found rate: strict (exact class) vs lenient (any seating class for seating targets)
    print("\n=== 5. Found rate: strict vs lenient (fraction of images) ===")
    t = df.pivot_table(index="abo_type", columns="model",
                       values=["found_strict", "found_lenient"]).round(3)
    print(t.to_string()); t.to_csv(f"{OUT}/found_rate.csv")
    print(f"\nsaved tables to {OUT}/")

if __name__ == "__main__":
    main()