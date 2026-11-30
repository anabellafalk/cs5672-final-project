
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

# At least this fraction of all hidden target points must
# be attributed to the selected occluder.
MIN_SELECTED_OCCLUDER_SHARE = 0.50

# Target image-space stability thresholds.
# Center displacement is normalized by the image diagonal.
MAX_TARGET_CENTER_SHIFT = 0.10

# Visible target bounding-box area relative to baseline.
MIN_TARGET_AREA_RATIO = 0.50
MAX_TARGET_AREA_RATIO = 2.00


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
    Safely handles NaN and infinite coordinates.
    """
    finite = np.isfinite(xy).all(axis=1)

    x = np.zeros(len(xy), dtype=np.int64)
    y = np.zeros(len(xy), dtype=np.int64)

    x[finite] = np.rint(xy[finite, 0]).astype(np.int64)
    y[finite] = np.rint(xy[finite, 1]).astype(np.int64)

    in_bounds = (
        finite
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
    frame_visible,
    target_id,
):
    H, W = frame_mask.shape

    x, y, in_bounds = get_point_pixels(
        frame_xy, W, H
    )

    # Only use points that are valid AND visible
    # in the baseline frame.
    good = (
        in_bounds
        & (frame_valid > 0.5)
        & (frame_visible > 0.5)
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


def get_instance_bbox(mask, instance_id):
    """
    Return the bounding box, center, and area of an instance.

    Coordinates use (x, y).
    Returns None if the instance is absent.
    """
    ys, xs = np.where(mask == instance_id)

    if len(xs) == 0:
        return None

    x_min = int(xs.min())
    x_max = int(xs.max())
    y_min = int(ys.min())
    y_max = int(ys.max())

    width = x_max - x_min + 1
    height = y_max - y_min + 1

    return {
        "bbox": [x_min, y_min, x_max, y_max],
        "center": [
            float((x_min + x_max) / 2),
            float((y_min + y_max) / 2),
        ],
        "area": int(len(xs)),
        "width": int(width),
        "height": int(height),
    }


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
        visibs[baseline_frame],
        target_id,
    )

    baseline_target_bbox = get_instance_bbox(
        baseline_mask,
        target_id
    )

    if baseline_target_bbox is None:
        return None

    image_height, image_width = baseline_mask.shape
    image_diagonal = np.sqrt(
        image_width ** 2 + image_height ** 2
    )

    point_indices = np.where(target_points)[0]

    if len(point_indices) < MIN_TARGET_POINTS:
        return None

    frame_stats = []
    occluder_counts = Counter()

    for t in range(baseline_frame, T):

        mask_path = find_numbered_file(
            data["mask_dir"],
            t,
            [".png", ".tif", ".tiff"]
        )

        mask = load_mask(mask_path)
        H, W = mask.shape

        # Visible target bounding box in this frame.
        target_bbox = get_instance_bbox(mask, target_id)

        # Reject frames where the target is completely invisible.
        if target_bbox is None:
            continue

        # Target center displacement relative to baseline.
        dx = (
            target_bbox["center"][0]
            - baseline_target_bbox["center"][0]
        )
        dy = (
            target_bbox["center"][1]
            - baseline_target_bbox["center"][1]
        )

        center_shift = float(
            np.sqrt(dx ** 2 + dy ** 2) / image_diagonal
        )

        # Apparent bounding-box area relative to baseline.
        target_area_ratio = float(
            target_bbox["area"]
            / max(baseline_target_bbox["area"], 1)
        )

        # Number of visible pixels belonging to the original target.
        target_pixel_area = int(np.sum(mask == target_id))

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

        # Calculate the area occupied by each instance.
        ids, counts = np.unique(mask, return_counts=True)

        instance_area_ratios = {
            int(instance_id): count / mask.size
            for instance_id, count in zip(ids, counts)
        }

        # Exclude large surfaces, such as the floor.
        MAX_OCCLUDER_AREA_RATIO = 0.20

        # Candidate occluders must:
        # 1. Be associated with invisible target points.
        # 2. Have a non-background instance label.
        # 3. Be different from the target.
        # 4. Occupy no more than 20% of the image.
        hidden = (
            usable
            & (~visible)
            & (labels != 0)
            & (labels != target_id)
        )

        eligible_occluder = np.array([
            instance_area_ratios.get(int(label), 1.0)
            <= MAX_OCCLUDER_AREA_RATIO
            for label in labels
        ])

        hidden = hidden & eligible_occluder

        hidden_labels = labels[hidden]

        for label in hidden_labels:
            occluder_counts[int(label)] += 1

        frame_stats.append({
            "frame": t,
            "usable": int(usable.sum()),
            "hidden_points": int(hidden.sum()),
            "hidden_labels": hidden_labels,
            "labels": labels,
            "usable_mask": usable,
            "target_pixel_area": target_pixel_area,

            # Target stability measurements.
            "target_center_shift": center_shift,
            "target_area_ratio": target_area_ratio,

            # Preserve path for selected-occluder measurements.
            "mask_path": str(mask_path),
        })

    if not occluder_counts:
        return None

    # Select the dominant occluder across the sequence.
    occluder_id, count = occluder_counts.most_common(1)[0]

    if count < MIN_OCCLUDER_POINTS:
        return None

    results = []

    for stats in frame_stats:

        labels = stats["labels"]
        usable = stats["usable_mask"]

        # Measure the selected occluder's visible bounding box.
        frame_mask = load_mask(stats["mask_path"])

        occluder_bbox = get_instance_bbox(
            frame_mask,
            occluder_id
        )

        if occluder_bbox is None:
            continue

        # Points hidden specifically by the selected occluder.
        selected_hidden = (
            usable
            & (labels == occluder_id)
        )

        occluded_by_selected = int(selected_hidden.sum())

        # Points hidden by ANY foreground instance.
        hidden_by_any = stats["hidden_points"]

        # Points hidden by instances other than the selected one.
        hidden_by_other = max(
            hidden_by_any - occluded_by_selected,
            0
        )

        # Fraction of all usable target points hidden by
        # the selected occluder. This remains the main
        # occlusion measurement used for the bins.
        occlusion = (
            occluded_by_selected
            / max(stats["usable"], 1)
        )

        # Fraction of all hidden points attributable to
        # the selected occluder.
        selected_occluder_share = (
            occluded_by_selected / hidden_by_any
            if hidden_by_any > 0
            else 0.0
        )

        # Other-instance occlusion relative to all usable points.
        other_occlusion = (
            hidden_by_other / max(stats["usable"], 1)
        )

        results.append({
            "frame": stats["frame"],
            "occlusion": float(occlusion),
            "other_occlusion": float(other_occlusion),
            "selected_occluder_share": float(
                selected_occluder_share
            ),
            "usable_points": stats["usable"],
            "occluded_points": occluded_by_selected,
            "other_occluded_points": hidden_by_other,
            "hidden_points": hidden_by_any,
            "target_pixel_area": stats["target_pixel_area"],

            "target_center_shift": stats["target_center_shift"],
            "target_area_ratio": stats["target_area_ratio"],

            "target_bbox": get_instance_bbox(
                frame_mask, target_id
            )["bbox"],
            "occluder_bbox": occluder_bbox["bbox"],
            "occluder_center": occluder_bbox["center"],
            "occluder_area": occluder_bbox["area"],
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

        # No valid frame in this occlusion range.
        if not candidates:
            print(
                f"No candidate found for {name} "
                f"({low:.0%}-{high:.0%})"
            )
            continue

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

    # Require at least baseline plus two occlusion levels.
    if len(selected) < 3:
        print(
            f"Only found {len(selected)} valid frames. "
            "At least 3 are required."
        )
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
    points_out = output_dir / "tracked_points"

    for directory in [
        rgb_out,
        instance_out,
        target_out,
        points_out,
    ]:
        directory.mkdir(exist_ok=True)

    records = []

    target_label = analysis["target_id"]
    occluder_label = analysis["occluder_id"]

    # ---------------------------------------------------------
    # Identify the original target's tracked points at baseline
    # ---------------------------------------------------------

    baseline_frame = selected[0]["frame"]

    baseline_mask = load_mask(
        find_numbered_file(
            data["mask_dir"],
            baseline_frame,
            [".png", ".tif", ".tiff"]
        )
    )

    target_point_ids = np.where(
        associate_target_points(
            baseline_mask,
            data["trajs"][baseline_frame],
            data["valids"][baseline_frame],
            data["visibs"][baseline_frame],
            target_label,
        )
    )[0]

    print(
        "\nOriginal target tracked points:",
        len(target_point_ids)
    )

    print("\nINSTANCE ID VALIDATION")
    print("----------------------")

    # ---------------------------------------------------------
    # Export each selected frame
    # ---------------------------------------------------------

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

        # Keep target and occluder identities fixed.
        target_mask = (mask == target_label).astype(np.uint8)
        occluder_mask = (mask == occluder_label).astype(np.uint8)

        if target_mask.sum() == 0:
            print(
                f"Skipping frame {frame}: "
                f"target instance {target_label} is fully occluded"
            )
            continue

        if occluder_mask.sum() == 0:
            raise ValueError(
                f"Occluder instance {occluder_label} is absent "
                f"from frame {frame}"
            )

        # -----------------------------------------------------
        # Get projected coordinates and visibility of original
        # target points in this frame.
        # -----------------------------------------------------

        xy = data["trajs"][frame, target_point_ids].copy()

        valid = (
            data["valids"][frame, target_point_ids] > 0.5
        )

        visible = (
            data["visibs"][frame, target_point_ids] > 0.5
        )

        x, y, in_bounds = get_point_pixels(
            xy,
            mask.shape[1],
            mask.shape[0],
        )

        usable = valid & in_bounds

        # Instance label at each projected point location.
        # -1 means the point is invalid or outside the image.
        labels = np.full(
            len(target_point_ids),
            -1,
            dtype=np.int64,
        )

        labels[usable] = mask[
            y[usable],
            x[usable],
        ]

        # -----------------------------------------------------
        # Classify tracked points for visualization.
        # -----------------------------------------------------

        visible_on_target = (
            usable
            & visible
            & (labels == target_label)
        )

        invisible_on_occluder = (
            usable
            & (~visible)
            & (labels == occluder_label)
        )

        invisible_on_other = (
            usable
            & (~visible)
            & (labels != occluder_label)
            & (labels != -1)
        )

        visible_on_other = (
            usable
            & visible
            & (labels != target_label)
        )

        print(f"\nFrame {frame}:")
        print(
            "  Visible on target:",
            int(visible_on_target.sum())
        )
        print(
            "  Invisible on selected occluder:",
            int(invisible_on_occluder.sum())
        )
        print(
            "  Invisible on other instances:",
            int(invisible_on_other.sum())
        )
        print(
            "  Visible on other instances:",
            int(visible_on_other.sum())
        )

        print(
            "  Projected instance labels:",
            Counter(labels[usable].tolist())
        )

        # -----------------------------------------------------
        # Save original RGB, full instance mask, and target mask.
        # -----------------------------------------------------

        rgb.save(
            rgb_out / f"frame_{frame:05d}.jpg"
        )

        np.save(
            instance_out / f"frame_{frame:05d}.npy",
            mask.astype(np.int32)
        )

        Image.fromarray(
            target_mask * 255
        ).save(
            target_out / f"frame_{frame:05d}.png"
        )

        # -----------------------------------------------------
        # Save tracked-point information.
        # -----------------------------------------------------

        np.savez_compressed(
            points_out / f"frame_{frame:05d}.npz",

            # Original PointOdyssey point IDs.
            point_ids=target_point_ids,

            # Projected image coordinates (x, y).
            xy=xy,

            # Point validity and visibility annotations.
            valid=valid,
            visible=visible,

            # Whether projected coordinates fall inside the image.
            in_bounds=in_bounds,
            usable=usable,

            # Instance mask label at each projected location.
            labels=labels,

            # Explicit point classifications.
            visible_on_target=visible_on_target,
            invisible_on_occluder=invisible_on_occluder,
            invisible_on_other=invisible_on_other,
            visible_on_other=visible_on_other,
        )

        # -----------------------------------------------------
        # Save frame metadata.
        # -----------------------------------------------------

        records.append({
            "frame": frame,
            "category": item["category"],
            # Occlusion caused by the selected occluder.
            "occlusion": item["occlusion"],

            # Occlusion caused by all other instances.
            "other_occlusion": item["other_occlusion"],

            # Fraction of all hidden points attributable to
            # the selected occluder.
            "selected_occluder_share": item["selected_occluder_share"],

            # Individual point counts.
            "occluded_points": item["occluded_points"],
            "other_occluded_points": item["other_occluded_points"],
            "hidden_points": item["hidden_points"],

            "visible_fraction_estimate": 1 - item["occlusion"],
            "target_id": target_label,
            "occluder_id": occluder_label,
            "target_points": analysis["target_points"],
            "usable_points": item["usable_points"],
            "occluded_points": item["occluded_points"],
            "target_pixel_area": int(target_mask.sum()),
            "occluder_pixel_area": int(occluder_mask.sum()),
            "visible_on_target": int(visible_on_target.sum()),
            "invisible_on_occluder": int(
                invisible_on_occluder.sum()
            ),
            "invisible_on_other": int(
                invisible_on_other.sum()
            ),
            "visible_on_other": int(
                visible_on_other.sum()
            ),
        })

    # ---------------------------------------------------------
    # Save metadata.
    # ---------------------------------------------------------

    metadata = {
        "source_sequence": data["seq"].name,
        "target_id": target_label,
        "occluder_id": occluder_label,
        "target_points": analysis["target_points"],
        "tracked_point_files": "tracked_points/",
        "tracked_point_fields": [
            "point_ids",
            "xy",
            "valid",
            "visible",
            "in_bounds",
            "usable",
            "labels",
            "visible_on_target",
            "invisible_on_occluder",
            "invisible_on_other",
            "visible_on_other",
        ],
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
    print(f"Tracked points saved to: {points_out}")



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
        default="./outputs/sequence_0001"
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
