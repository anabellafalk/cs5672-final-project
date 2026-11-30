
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


def overlay_instances(
    rgb,
    target_mask,
    instance_mask,
    target_id,
    occluder_id,
    alpha=0.40,
):
    """
    Overlay the visible target in green and the selected
    occluder in red on the original RGB image.
    """
    result = rgb.astype(np.float32).copy()

    target_pixels = target_mask > 0
    occluder_pixels = instance_mask == occluder_id

    target_color = np.array(
        [0, 255, 0], dtype=np.float32
    )

    occluder_color = np.array(
        [255, 0, 0], dtype=np.float32
    )

    result[target_pixels] = (
        (1 - alpha) * result[target_pixels]
        + alpha * target_color
    )

    result[occluder_pixels] = (
        (1 - alpha) * result[occluder_pixels]
        + alpha * occluder_color
    )

    return np.clip(result, 0, 255).astype(np.uint8)



def save_contact_sheet(
    images,
    records,
    output_path,
    title,
    image_type="rgb",
    point_data=None,
):
    """
    Save a horizontal contact sheet.
    Optionally draw tracked-point classifications.
    """
    n = len(images)

    if n == 0:
        return

    fig, axes = plt.subplots(
        1,
        n,
        figsize=(5 * n, 5),
        squeeze=False,
    )

    for i, (image, record) in enumerate(
        zip(images, records)
    ):
        ax = axes[0, i]

        if image_type == "mask":
            ax.imshow(image, cmap="gray", vmin=0, vmax=255)
        else:
            ax.imshow(image)

        # Draw projected target points.
        if point_data is not None:
            points = point_data[i]
            xy = points["xy"]

            categories = [
                (
                    "visible_on_target",
                    "lime",
                    "o",
                    "Visible on target",
                ),
                (
                    "invisible_on_occluder",
                    "red",
                    "x",
                    "Hidden by selected occluder",
                ),
                (
                    "invisible_on_other",
                    "yellow",
                    "x",
                    "Hidden elsewhere",
                ),
                (
                    "visible_on_other",
                    "magenta",
                    "+",
                    "Visible outside target",
                ),
            ]

            for key, color, marker, label in categories:
                selected_points = points[key].astype(bool)

                if not selected_points.any():
                    continue

                ax.scatter(
                    xy[selected_points, 0],
                    xy[selected_points, 1],
                    c=color,
                    marker=marker,
                    s=22,
                    linewidths=1.2,
                    label=label,
                )

        if image_type == "overlay":
            ax.set_title(
                f"{record['category']}\n"
                f"Frame {record['frame']}\n"
                f"Occlusion: {record['occlusion']:.1%}"
            )
        else:
            ax.set_title(
                f"{record['category']}\n"
                f"Frame {record['frame']}"
            )

        ax.axis("off")

    from matplotlib.lines import Line2D

    if point_data is not None:
        legend_elements = [
            Line2D(
                [0], [0],
                marker="o",
                color="w",
                markerfacecolor="lime",
                markersize=7,
                label="Visible on target",
            ),
            Line2D(
                [0], [0],
                marker="x",
                color="red",
                markersize=7,
                label="Invisible on selected occluder",
            ),
            Line2D(
                [0], [0],
                marker="x",
                color="yellow",
                markersize=7,
                label="Invisible on other instances",
            ),
            Line2D(
                [0], [0],
                marker="+",
                color="magenta",
                markersize=7,
                label="Visible outside target",
            ),
        ]

        fig.legend(
            handles=legend_elements,
            loc="lower center",
            ncol=4,
            fontsize=8,
        )

        fig.subplots_adjust(bottom=0.15)

    fig.suptitle(title, fontsize=15)
    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close()


def validate_sequence(sequence_dir):
    sequence_dir = Path(sequence_dir)

    with open(sequence_dir / "metadata.json") as f:
        metadata = json.load(f)

    records = metadata["frames"]

    rgb_dir = sequence_dir / "rgb"
    instance_dir = sequence_dir / "instance_masks"
    target_dir = sequence_dir / "target_masks"
    points_dir = sequence_dir / "tracked_points"

    target_id = metadata["target_id"]
    occluder_id = metadata["occluder_id"]

    report = []
    valid_records = []

    rgb_images = []
    target_masks = []
    overlays = []
    tracked_point_data = []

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
        points_path = points_dir / f"{frame_name}.npz"

        checks = {
            "rgb_exists": rgb_path.exists(),
            "instance_exists": instance_path.exists(),
            "target_exists": target_path.exists(),
            "points_exist": points_path.exists(),
        }

        if not all(checks.values()):
            errors.append(
                f"Missing files for frame {frame}: {checks}"
            )
            continue

        rgb = load_rgb(rgb_path)
        instance = load_instance_mask(instance_path)
        target = load_binary_mask(target_path)

        # Load projected target points and their classifications.
        point_file = np.load(points_path)

        point_data = {
            key: point_file[key]
            for key in point_file.files
        }
        point_file.close()

        # Check that all point arrays have matching lengths.
        point_count = len(point_data["point_ids"])

        point_shapes_valid = all(
            len(point_data[key]) == point_count
            for key in [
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
            ]
        )

        if not point_shapes_valid:
            errors.append(
                f"Tracked-point array length mismatch at frame {frame}"
            )
            continue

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

        # Target mask should match the visible target
        # in the full-scene instance mask.
        expected_target = (
            (instance == target_id).astype(np.uint8) * 255
        )

        mask_match = np.array_equal(
            target.astype(np.uint8),
            expected_target,
        )

        # Confirm that the selected occluder is present.
        occluder_present = np.any(
            instance == occluder_id
        )

        # Target and occluder should have distinct IDs.
        distinct_ids = target_id != occluder_id

        # Pixel area statistics
        target_area = int((target > 0).sum())

        occluder_area = int(
            (instance == occluder_id).sum()
        )

        total_pixels = target.shape[0] * target.shape[1]

        target_area_fraction = (
            target_area / total_pixels
        )

        occluder_area_fraction = (
            occluder_area / total_pixels
        )

        estimated_occlusion = float(
            record["occlusion"]
        )

        # Chronological and monotonic checks
        chronological = frame > previous_frame

        increasing = (
            estimated_occlusion > previous_occlusion
        )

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

        # -------------------------------------------------
        # Create RGB overlay
        # -------------------------------------------------

        overlay = overlay_instances(
            rgb,
            target,
            instance,
            target_id,
            occluder_id,
        )

        # Store images and records together so they
        # cannot become misaligned if a frame is skipped.
        rgb_images.append(rgb)
        target_masks.append(target)
        overlays.append(overlay)
        tracked_point_data.append(point_data)
        valid_records.append(record)

        report.append({
            "frame": frame,
            "category": record["category"],
            "point_occlusion": estimated_occlusion,
            "target_pixel_area": target_area,
            "target_area_fraction": target_area_fraction,
            "occluder_pixel_area": occluder_area,
            "occluder_area_fraction": occluder_area_fraction,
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
        index=False,
    )

    # -------------------------------------------------
    # Contact sheet: RGB
    # -------------------------------------------------

    save_contact_sheet(
        overlays,
        valid_records,
        sequence_dir / "tracked_point_overlay_contact_sheet.png",
        "Target (Green) and Occluder (Red) with Tracked Points",
        image_type="overlay",
        point_data=tracked_point_data,
    )

    # -------------------------------------------------
    # Contact sheet: target masks
    # -------------------------------------------------

    save_contact_sheet(
        target_masks,
        valid_records,
        sequence_dir / "target_mask_contact_sheet.png",
        "Visible Target Masks",
        image_type="mask",
    )

    # -------------------------------------------------
    # Contact sheet: target + occluder overlays
    # -------------------------------------------------

    save_contact_sheet(
        overlays,
        valid_records,
        sequence_dir / "segmentation_overlay_contact_sheet.png",
        "Target (Green) and Occluder (Red)",
        image_type="overlay",
    )

    # -------------------------------------------------
    # Occlusion progression
    # -------------------------------------------------

    frames = [
        r["frame"] for r in valid_records
    ]

    occlusion = [
        r["occlusion"] * 100
        for r in valid_records
    ]

    target_areas = [
        r["target_pixel_area"]
        for r in report
    ]

    fig, ax1 = plt.subplots(figsize=(10, 5))

    ax1.plot(
        frames,
        occlusion,
        marker="o",
        label="Tracked-point occlusion",
    )

    ax1.set_xlabel("Frame")
    ax1.set_ylabel("Tracked-point occlusion (%)")
    ax1.set_title("Target Occlusion Progression")
    ax1.grid(True)

    # Show visible target area on a second axis.
    ax2 = ax1.twinx()

    ax2.plot(
        frames,
        target_areas,
        marker="s",
        linestyle="--",
        label="Visible target pixels",
    )

    ax2.set_ylabel("Visible target mask pixels")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()

    ax1.legend(
        lines1 + lines2,
        labels1 + labels2,
        loc="best",
    )

    plt.tight_layout()

    plt.savefig(
        sequence_dir / "occlusion_progression.png",
        dpi=150,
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
            report_df["checks_passed"].all(),
        )

        print("\nFRAME STATISTICS")
        print("----------------")

        print(
            report_df[
                [
                    "category",
                    "frame",
                    "point_occlusion",
                    "target_pixel_area",
                    "occluder_pixel_area",
                ]
            ].to_string(index=False)
        )

    print("\nErrors:", len(errors))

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
        required=True,
    )

    args = parser.parse_args()

    success = validate_sequence(args.sequence)

    if not success:
        raise SystemExit(1)
