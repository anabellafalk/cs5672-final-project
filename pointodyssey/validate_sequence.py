
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image


def load_rgb(path):
    return np.asarray(
        Image.open(path).convert("RGB")
    )


def load_binary_mask(path):
    arr = np.asarray(Image.open(path))

    if arr.ndim == 3:
        arr = arr[..., 0]

    return arr


def load_instance_mask(path):
    return np.load(path)


def overlay_mask(rgb, mask, alpha=0.45):
    """
    Overlay target mask on RGB image.
    """
    result = rgb.astype(np.float32).copy()

    color = np.array([255, 0, 0], dtype=np.float32)

    result[mask > 0] = (
        (1 - alpha) * result[mask > 0]
        + alpha * color
    )

    return np.clip(result, 0, 255).astype(np.uint8)


def validate_sequence(sequence_dir):
    sequence_dir = Path(sequence_dir)

    with open(sequence_dir / "metadata.json") as f:
        metadata = json.load(f)

    records = metadata["frames"]

    rgb_dir = sequence_dir / "rgb"
    instance_dir = sequence_dir / "instance_masks"
    target_dir = sequence_dir / "target_masks"

    target_id = metadata["target_id"]
    occluder_id = metadata["occluder_id"]

    report = []

    rgb_images = []
    target_masks = []
    overlays = []

    errors = []

    previous_frame = -1
    previous_occlusion = -1.0

    # -------------------------------------------------
    # Validate each exported frame
    # -------------------------------------------------

    for record in records:

        frame = record["frame"]
        frame_name = f"frame_{frame:05d}"

        rgb_path = rgb_dir / f"{frame_name}.jpg"
        instance_path = instance_dir / f"{frame_name}.npy"
        target_path = target_dir / f"{frame_name}.png"

        checks = {
            "rgb_exists": rgb_path.exists(),
            "instance_exists": instance_path.exists(),
            "target_exists": target_path.exists(),
        }

        if not all(checks.values()):
            errors.append(
                f"Missing files for frame {frame}: {checks}"
            )
            continue

        rgb = load_rgb(rgb_path)
        instance = load_instance_mask(instance_path)
        target = load_binary_mask(target_path)

        # Dimensions
        dimensions_match = (
            rgb.shape[:2] == instance.shape
            and rgb.shape[:2] == target.shape
        )

        if not dimensions_match:
            errors.append(
                f"Dimension mismatch at frame {frame}"
            )
            continue

        # Binary target mask
        binary_values = set(np.unique(target).tolist())
        binary_valid = binary_values.issubset({0, 255})

        # Target mask should match the corresponding
        # visible instance in the full-scene mask.
        expected_target = (instance == target_id).astype(
            np.uint8
        ) * 255

        mask_match = np.array_equal(
            target.astype(np.uint8),
            expected_target
        )

        # Confirm that the occluder is present.
        occluder_present = np.any(
            instance == occluder_id
        )

        # Target and occluder should be different IDs.
        distinct_ids = target_id != occluder_id

        # Pixel area statistics
        target_area = int((target > 0).sum())
        occluder_area = int(
            (instance == occluder_id).sum()
        )

        estimated_occlusion = float(
            record["occlusion"]
        )

        # Chronological and monotonic checks
        chronological = frame > previous_frame
        increasing = estimated_occlusion > previous_occlusion

        if record["category"] == "baseline":
            increasing = True

        checks.update({
            "dimensions_match": dimensions_match,
            "binary_mask": binary_valid,
            "target_mask_matches_instance": mask_match,
            "occluder_present": occluder_present,
            "distinct_ids": distinct_ids,
            "chronological": chronological,
            "increasing_occlusion": increasing,
            "target_area_nonzero": target_area > 0,
        })

        if not all(checks.values()):
            errors.append(
                f"Validation failure at frame {frame}: {checks}"
            )

        # Compare pixel area with baseline area.
        # This is diagnostic, not the point-based
        # occlusion ground truth.
        rgb_images.append(rgb)
        target_masks.append(target)
        overlays.append(
            overlay_mask(rgb, target)
        )

        report.append({
            "frame": frame,
            "category": record["category"],
            "point_occlusion": estimated_occlusion,
            "target_pixel_area": target_area,
            "occluder_pixel_area": occluder_area,
            "checks_passed": all(checks.values()),
        })

        previous_frame = frame
        previous_occlusion = estimated_occlusion

    # -------------------------------------------------
    # Generate validation report
    # -------------------------------------------------

    report_df = pd.DataFrame(report)

    report_df.to_csv(
        sequence_dir / "validation_report.csv",
        index=False
    )

    # -------------------------------------------------
    # Contact sheet: RGB
    # -------------------------------------------------

    n = len(rgb_images)

    if n == 0:
        raise RuntimeError("No valid frames to visualize")

    fig, axes = plt.subplots(
        1, n,
        figsize=(5 * n, 5),
        squeeze=False
    )

    for i, (image, record) in enumerate(
        zip(rgb_images, records)
    ):
        axes[0, i].imshow(image)

        axes[0, i].set_title(
            f"{record['category']}\n"
            f"Frame {record['frame']}\n"
            f"Occlusion: {record['occlusion']:.1%}"
        )

        axes[0, i].axis("off")

    plt.tight_layout()

    plt.savefig(
        sequence_dir / "rgb_contact_sheet.png",
        dpi=150
    )

    plt.close()

    # -------------------------------------------------
    # Contact sheet: target masks
    # -------------------------------------------------

    fig, axes = plt.subplots(
        1, n,
        figsize=(5 * n, 5),
        squeeze=False
    )

    for i, (mask, record) in enumerate(
        zip(target_masks, records)
    ):
        axes[0, i].imshow(mask, cmap="gray")

        axes[0, i].set_title(
            f"{record['category']}\n"
            f"Frame {record['frame']}"
        )

        axes[0, i].axis("off")

    plt.tight_layout()

    plt.savefig(
        sequence_dir / "target_mask_contact_sheet.png",
        dpi=150
    )

    plt.close()

    # -------------------------------------------------
    # Contact sheet: overlays
    # -------------------------------------------------

    fig, axes = plt.subplots(
        1, n,
        figsize=(5 * n, 5),
        squeeze=False
    )

    for i, (image, record) in enumerate(
        zip(overlays, records)
    ):
        axes[0, i].imshow(image)

        axes[0, i].set_title(
            f"{record['category']}\n"
            f"Occlusion: {record['occlusion']:.1%}"
        )

        axes[0, i].axis("off")

    plt.tight_layout()

    plt.savefig(
        sequence_dir / "overlay_contact_sheet.png",
        dpi=150
    )

    plt.close()

    # -------------------------------------------------
    # Occlusion progression
    # -------------------------------------------------

    frames = [r["frame"] for r in records]

    occlusion = [
        r["occlusion"] * 100
        for r in records
    ]

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(
        frames,
        occlusion,
        marker="o"
    )

    ax.set_xlabel("Frame")
    ax.set_ylabel("Estimated occlusion (%)")
    ax.set_title("Target object occlusion progression")

    ax.grid(True)

    plt.tight_layout()

    plt.savefig(
        sequence_dir / "occlusion_progression.png",
        dpi=150
    )

    plt.close()

    # -------------------------------------------------
    # Final summary
    # -------------------------------------------------

    print("\nVALIDATION SUMMARY")
    print("------------------")

    print("Target ID:", target_id)
    print("Occluder ID:", occluder_id)
    print("Frames exported:", len(report_df))

    if len(report_df):
        print(
            "All frame checks passed:",
            report_df["checks_passed"].all()
        )

    print("Errors:", len(errors))

    for error in errors:
        print("ERROR:", error)

    if len(report_df) == len(records) and not errors:
        print("\nALL CHECKS PASSED")
    else:
        print("\nVALIDATION FAILED")

    return len(errors) == 0


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--sequence",
        required=True
    )

    args = parser.parse_args()

    success = validate_sequence(args.sequence)

    if not success:
        raise SystemExit(1)
