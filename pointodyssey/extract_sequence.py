
import argparse
import json
import shutil
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

OCCLUSION_BINS = [
    ("baseline", 0.00, 0.05),
    ("light",    0.10, 0.30),
    ("moderate", 0.30, 0.60),
    ("heavy",    0.60, 0.85),
]

MIN_TARGET_POINTS = 30
MIN_OCCLUDER_POINTS = 10
MIN_OCCLUDED_FRAMES = 2

MIN_MASK_AREA_RATIO = 0.005  # 0.5% of image
MAX_MASK_AREA_RATIO = 0.30   # 30% of image


# ---------------------------------------------------------
# Data loading
# ---------------------------------------------------------

def load_mask(path):
    arr = np.asarray(Image.open(path))

    if arr.ndim == 2:
        return arr.astype(np.int64)

    if arr.ndim == 3:
        rgb = arr[..., :3].astype(np.int64)
        return (
            (rgb[..., 0] << 16)
            | (rgb[..., 1] << 8)
            | rgb[..., 2]
        )

    raise ValueError(f"Unsupported mask shape: {arr.shape}")


def find_numbered_file(directory, index, extensions):
    directory = Path(directory)

    matches = []
    for ext in extensions:
        matches.extend(directory.glob(f"*{index:05d}{ext}"))

    if not matches:
        raise FileNotFoundError(
            f"Cannot find frame {index:05d} in {directory}"
        )

    return sorted(matches)[0]


def get_point_pixels(xy, width, height):
    """
    Convert trajectory coordinates to integer pixel coordinates.
    Returns coordinates and an in-bounds mask.
    """
    x = np.rint(xy[:, 0]).astype(np.int64)
    y = np.rint(xy[:, 1]).astype(np.int64)

    in_bounds = (
        np.isfinite(xy).all(axis=1)
        & (x >= 0)
        & (x < width)
        & (y >= 0)
        & (y < height)
    )

    return x, y, in_bounds


# ---------------------------------------------------------
# Load sequence
# ---------------------------------------------------------

def load_sequence(seq, mask_dir_name):
    seq = Path(seq)

    anno = np.load(seq / "anno.npz", allow_pickle=False)

    trajs = anno["trajs_2d"].astype(np.float32)
    visibs = anno["visibs"].astype(np.float32)
    valids = anno["valids"].astype(np.float32)

    if trajs.ndim != 3 or trajs.shape[-1] != 2:
        raise ValueError("Expected trajs_2d shape (T, N, 2)")

    T, N, _ = trajs.shape

    if visibs.shape != (T, N) or valids.shape != (T, N):
        raise ValueError("Annotation dimensions do not match")

    rgb_dir = seq / "rgbs"
    mask_dir = seq / mask_dir_name

    return {
        "seq": seq,
        "rgb_dir": rgb_dir,
        "mask_dir": mask_dir,
        "trajs": trajs,
        "visibs": visibs,
        "valids": valids,
        "T": T,
        "N": N,
    }


# ---------------------------------------------------------
# Associate points with target instances
# ---------------------------------------------------------

def associate_target_points(
    frame_mask,
    frame_xy,
    frame_valid,
    target_id,
):
    H, W = frame_mask.shape

    x, y, in_bounds = get_point_pixels(
        frame_xy, W, H
    )

    good = (
        in_bounds
        & (frame_valid > 0.5)
    )

    point_labels = np.full(
        len(frame_xy), -1, dtype=np.int64
    )

    point_labels[good] = frame_mask[
        y[good], x[good]
    ]

    target_points = (
        good
        & (point_labels == target_id)
    )

    return target_points


# ---------------------------------------------------------
# Analyze one target
# ---------------------------------------------------------

def analyze_target(data, baseline_frame, target_id):
    trajs = data["trajs"]
    visibs = data["visibs"]
    valids = data["valids"]

    T, N = valids.shape

    baseline_mask = load_mask(
        find_numbered_file(
            data["mask_dir"],
            baseline_frame,
            [".png", ".tif", ".tiff"]
        )
    )

    target_points = associate_target_points(
        baseline_mask,
        trajs[baseline_frame],
        valids[baseline_frame],
        target_id,
    )

    point_indices = np.where(target_points)[0]

    if len(point_indices) < MIN_TARGET_POINTS:
        return None

    # Store frame-level statistics.
    frame_stats = []

    # Count which instance IDs cover hidden target points.
    occluder_counts = Counter()

    for t in range(baseline_frame, T):

        mask_path = find_numbered_file(
            data["mask_dir"],
            t,
            [".png", ".tif", ".tiff"]
        )

        mask = load_mask(mask_path)
        H, W = mask.shape

        xy = trajs[t, point_indices]
        valid = valids[t, point_indices] > 0.5
        visible = visibs[t, point_indices] > 0.5

        x, y, in_bounds = get_point_pixels(
            xy, W, H
        )

        usable = valid & in_bounds

        if usable.sum() < MIN_TARGET_POINTS:
            continue

        labels = np.full(
            len(point_indices), -1, dtype=np.int64
        )

        labels[usable] = mask[
            y[usable], x[usable]
        ]

        # A point is considered hidden when the
        # annotation says invisible and the projected
        # pixel belongs to another foreground instance.
        hidden = (
            usable
            & (~visible)
            & (labels != 0)
            & (labels != target_id)
        )

        hidden_labels = labels[hidden]

        for label in hidden_labels:
            occluder_counts[int(label)] += 1

        frame_stats.append({
            "frame": t,
            "usable": int(usable.sum()),
            "visible": int((usable & visible).sum()),
            "hidden_labels": hidden_labels,
            "labels": labels,
            "usable_mask": usable,
        })

    if not occluder_counts:
        return None

    # Select the dominant occluder.
    occluder_id, count = occluder_counts.most_common(1)[0]

    if count < MIN_OCCLUDER_POINTS:
        return None

    # Recalculate frame-level ratios for this pair.
    results = []

    for stats in frame_stats:

        labels = stats["labels"]
        usable = stats["usable_mask"]

        # Only count hidden points attributed to
        # the selected occluder.
        occluded = np.sum(
            (labels == occluder_id) & usable
        )

        # Also require the points to be annotated
        # as invisible.
        # The projected mask label is the evidence
        # for which instance is in front.
        frame = stats["frame"]

        xy = trajs[frame, point_indices]
        mask_shape = load_mask(
            find_numbered_file(
                data["mask_dir"],
                frame,
                [".png", ".tif", ".tiff"]
            )
        ).shape

        x, y, in_bounds = get_point_pixels(
            xy, mask_shape[1], mask_shape[0]
        )

        visible = visibs[frame, point_indices] > 0.5
        valid = valids[frame, point_indices] > 0.5

        actually_hidden = (
            usable
            & valid
            & in_bounds
            & (~visible)
            & (labels == occluder_id)
        )

        occluded = int(actually_hidden.sum())

        ratio = occluded / max(stats["usable"], 1)

        results.append({
            "frame": frame,
            "occlusion": float(ratio),
            "usable_points": stats["usable"],
            "occluded_points": occluded,
        })

    return {
        "target_id": int(target_id),
        "occluder_id": int(occluder_id),
        "target_points": int(len(point_indices)),
        "results": results,
    }


# ---------------------------------------------------------
# Select increasing occlusion frames
# ---------------------------------------------------------

def select_frames(analysis):
    results = analysis["results"]

    baseline_candidates = [
        r for r in results
        if r["occlusion"] <= 0.05
    ]

    if not baseline_candidates:
        return None

    baseline = baseline_candidates[0]

    selected = [{
        **baseline,
        "category": "baseline"
    }]

    previous_frame = baseline["frame"]
    previous_ratio = baseline["occlusion"]

    for name, low, high in OCCLUSION_BINS[1:]:

        candidates = [
            r for r in results
            if (
                r["frame"] > previous_frame
                and low <= r["occlusion"] <= high
                and r["occlusion"] > previous_ratio
            )
        ]

        if not candidates:
            continue

        # Choose the candidate nearest the middle
        # of the desired occlusion range.
        midpoint = (low + high) / 2

        best = min(
            candidates,
            key=lambda r: abs(r["occlusion"] - midpoint)
        )

        selected.append({
            **best,
            "category": name
        })

        previous_frame = best["frame"]
        previous_ratio = best["occlusion"]

    if len(selected) < 3:
        return None

    return selected


# ---------------------------------------------------------
# Export
# ---------------------------------------------------------

def export_sequence(
    data,
    analysis,
    selected,
    output_dir,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rgb_out = output_dir / "rgb"
    instance_out = output_dir / "instance_masks"
    target_out = output_dir / "target_masks"

    for directory in [rgb_out, instance_out, target_out]:
        directory.mkdir(exist_ok=True)

    records = []

    for item in selected:

        frame = item["frame"]

        rgb_path = find_numbered_file(
            data["rgb_dir"],
            frame,
            [".jpg", ".jpeg", ".png"]
        )

        mask_path = find_numbered_file(
            data["mask_dir"],
            frame,
            [".png", ".tif", ".tiff"]
        )

        rgb = Image.open(rgb_path).convert("RGB")
        mask = load_mask(mask_path)

        # Infer the target's current instance label
        # from the majority vote of visible tracked points.
        point_ids = np.where(
            associate_target_points(
                load_mask(
                    find_numbered_file(
                        data["mask_dir"],
                        selected[0]["frame"],
                        [".png", ".tif", ".tiff"]
                    )
                ),
                data["trajs"][selected[0]["frame"]],
                data["valids"][selected[0]["frame"]],
                analysis["target_id"],
            )
        )[0]

        xy = data["trajs"][frame, point_ids]
        x, y, in_bounds = get_point_pixels(
            xy, mask.shape[1], mask.shape[0]
        )

        visible = (
            (data["visibs"][frame, point_ids] > 0.5)
            & (data["valids"][frame, point_ids] > 0.5)
            & in_bounds
        )

        visible_labels = mask[y[visible], x[visible]]

        if len(visible_labels) == 0:
            raise ValueError(
                f"No visible target points in frame {frame}"
            )

        target_label = int(
            Counter(visible_labels.tolist()).most_common(1)[0][0]
        )

        # Check that the majority-voted target label
        # is consistent with the original target ID.
        # This is an important validation of identity.
        if target_label != analysis["target_id"]:
            raise ValueError(
                f"Target ID changed at frame {frame}: "
                f"{analysis['target_id']} -> {target_label}. "
                "Need trajectory-based instance association."
            )

        # Save original RGB and full instance labels.
        rgb.save(rgb_out / f"frame_{frame:05d}.jpg")

        np.save(
            instance_out / f"frame_{frame:05d}.npy",
            mask.astype(np.int32)
        )

        # Binary visible target mask.
        target_mask = (mask == target_label).astype(np.uint8)

        Image.fromarray(
            target_mask * 255
        ).save(
            target_out / f"frame_{frame:05d}.png"
        )

        records.append({
            "frame": frame,
            "category": item["category"],
            "occlusion": item["occlusion"],
            "visible_fraction_estimate": 1 - item["occlusion"],
            "target_id": target_label,
            "occluder_id": analysis["occluder_id"],
            "target_points": analysis["target_points"],
            "usable_points": item["usable_points"],
            "occluded_points": item["occluded_points"],
        })

    # Save metadata.
    metadata = {
        "source_sequence": data["seq"].name,
        "target_id": analysis["target_id"],
        "occluder_id": analysis["occluder_id"],
        "target_points": analysis["target_points"],
        "frames": records,
        "occlusion_definition": (
            "Fraction of valid in-frame target trajectories "
            "that are invisible and project onto the selected "
            "occluder instance."
        ),
    }

    with open(output_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=4)

    pd.DataFrame(records).to_csv(
        output_dir / "frames.csv",
        index=False
    )

    print(f"\nExported sequence to: {output_dir}")


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def main(args):
    data = load_sequence(
        args.sequence,
        args.mask_dir
    )

    baseline_mask = load_mask(
        find_numbered_file(
            data["mask_dir"],
            args.baseline_frame,
            [".png", ".tif", ".tiff"]
        )
    )

    # Find candidate instances in the baseline frame.
    instance_ids, instance_areas = np.unique(
        baseline_mask,
        return_counts=True
    )

    total_pixels = baseline_mask.size

    # Exclude background (0) and instances that are
    # implausibly small or large.
    valid_candidates = []

    for instance_id, area in zip(instance_ids, instance_areas):

        if instance_id == 0:
            continue

        area_ratio = area / total_pixels

        if (
            MIN_MASK_AREA_RATIO
            <= area_ratio
            <= MAX_MASK_AREA_RATIO
        ):
            valid_candidates.append(instance_id)

    instance_ids = np.array(valid_candidates)

    if args.target_id is not None:
        if args.target_id not in instance_ids:
            raise ValueError(
                f"Target ID {args.target_id} was excluded by "
                "the mask area filter. Check its area or adjust "
                "MIN_MASK_AREA_RATIO / MAX_MASK_AREA_RATIO."
            )

        instance_ids = np.array([args.target_id])

    print("\nBASELINE INSTANCE SUMMARY")
    print("-------------------------")

    for instance_id in np.unique(baseline_mask):
        if instance_id == 0:
            continue

        area = np.sum(baseline_mask == instance_id)
        area_ratio = area / baseline_mask.size

        print(
            f"Instance {instance_id:>6}: "
            f"{area:>8} pixels "
            f"({area_ratio:.1%} of image)"
        )

    print("\nEligible target IDs:", instance_ids.tolist())

    print("Frames:", data["T"])
    print("Tracked points:", data["N"])
    print("Candidate target IDs:", len(instance_ids))

    candidates = []

    for target_id in tqdm(instance_ids):

        analysis = analyze_target(
            data,
            args.baseline_frame,
            int(target_id)
        )

        if analysis is None:
            continue

        selected = select_frames(analysis)

        if selected is None:
            continue

        # Prefer pairs with more target points and
        # more selected occlusion levels.
        score = (
            len(selected) * 1000
            + analysis["target_points"]
        )

        candidates.append(
            (score, analysis, selected)
        )

    if not candidates:
        raise RuntimeError(
            "No suitable target-occluder pair found. "
            "Try another baseline frame or inspect the mask "
            "encoding and annotation alignment."
        )

    candidates.sort(key=lambda x: x[0], reverse=True)

    _, best_analysis, best_selected = candidates[0]

    print("\nSELECTED PAIR")
    print("-------------")
    print("Target:", best_analysis["target_id"])
    print("Occluder:", best_analysis["occluder_id"])

    for item in best_selected:
        print(
            item["category"],
            "frame:", item["frame"],
            "occlusion:", round(item["occlusion"], 3)
        )

    export_sequence(
        data,
        best_analysis,
        best_selected,
        args.output
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--sequence",
        required=True
    )

    parser.add_argument(
        "--output",
        default="/outputs/sequence_0001"
    )

    parser.add_argument(
        "--baseline-frame",
        type=int,
        default=0
    )

    parser.add_argument(
        "--target-id",
        type=int,
        default=None,
        help="Optional instance ID in the baseline frame"
    )

    parser.add_argument(
        "--mask-dir",
        default="masks"
    )

    main(parser.parse_args())
