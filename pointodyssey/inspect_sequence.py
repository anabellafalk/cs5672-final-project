
import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


def load_mask(path):
    """
    Preserve integer labels in grayscale/palette masks.
    For RGB masks, encode each color as one integer ID.
    """
    img = Image.open(path)
    arr = np.asarray(img)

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
    """Find a file whose name ends with the requested frame number."""
    directory = Path(directory)

    matches = []
    for ext in extensions:
        matches.extend(directory.glob(f"*{index:05d}{ext}"))

    if not matches:
        raise FileNotFoundError(
            f"No frame {index:05d} found in {directory}"
        )

    return sorted(matches)[0]


def main(args):
    seq = Path(args.sequence)

    rgb_dir = seq / "rgbs"
    mask_dir = seq / args.mask_dir
    anno_path = seq / "anno.npz"

    assert anno_path.exists(), anno_path
    assert rgb_dir.exists(), rgb_dir
    assert mask_dir.exists(), mask_dir

    # Load annotations
    anno = np.load(anno_path, allow_pickle=False)

    print("\nANNOTATION KEYS")
    print("----------------")

    for key in anno.files:
        arr = anno[key]
        print(f"{key}: shape={arr.shape}, dtype={arr.dtype}")

    required = ["trajs_2d", "visibs", "valids"]

    for key in required:
        if key not in anno:
            raise KeyError(f"Missing annotation: {key}")

    trajs = anno["trajs_2d"]
    visibs = anno["visibs"]
    valids = anno["valids"]

    T, N, D = trajs.shape

    print("\nTRAJECTORY INFORMATION")
    print("----------------------")
    print("Frames:", T)
    print("Points:", N)
    print("Coordinate dimensions:", D)
    print("Visibility shape:", visibs.shape)
    print("Validity shape:", valids.shape)

    print("\nVISIBILITY STATISTICS")
    print("---------------------")
    print("Mean visibility:", visibs.mean())
    print("Mean validity:", valids.mean())

    # Inspect one frame
    frame = args.frame

    rgb_path = find_numbered_file(
        rgb_dir, frame, [".jpg", ".jpeg", ".png"]
    )
    mask_path = find_numbered_file(
        mask_dir, frame, [".png", ".tif", ".tiff"]
    )

    rgb = np.asarray(Image.open(rgb_path).convert("RGB"))
    mask = load_mask(mask_path)

    if rgb.shape[:2] != mask.shape:
        raise ValueError(
            f"RGB/mask dimension mismatch: "
            f"{rgb.shape[:2]} vs {mask.shape}"
        )

    ids, counts = np.unique(mask, return_counts=True)

    print("\nINSTANCE MASK INFORMATION")
    print("--------------------------")
    print("Mask shape:", mask.shape)
    print("Unique IDs:", len(ids))
    print("Instance IDs:", ids[:100])
    print("Pixel counts:", counts[:100])

    # Plot RGB and instance masks
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    axes[0].imshow(rgb)
    axes[0].set_title(f"RGB frame {frame}")

    axes[1].imshow(mask, cmap="nipy_spectral")
    axes[1].set_title("Instance segmentation")

    axes[2].imshow(mask == ids[-1], cmap="gray")
    axes[2].set_title(f"Example instance ID: {ids[-1]}")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    plt.savefig("sequence_inspection.png", dpi=150)
    plt.show()

    # Inspect trajectory distribution in the selected frame
    xy = trajs[frame]
    visible = (visibs[frame] > 0.5) & (valids[frame] > 0.5)

    fig, ax = plt.subplots(figsize=(12, 7))
    ax.imshow(rgb)
    ax.scatter(
        xy[visible, 0],
        xy[visible, 1],
        s=2,
        c="lime"
    )
    ax.set_title("Visible tracked points")
    ax.axis("off")

    plt.tight_layout()
    plt.savefig("trajectory_inspection.png", dpi=150)
    plt.show()

    print("\nInspection complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--sequence",
        required=True,
        help="Path to one PointOdyssey sequence"
    )

    parser.add_argument(
        "--frame",
        type=int,
        default=0
    )

    parser.add_argument(
        "--mask-dir",
        default="masks"
    )

    main(parser.parse_args())
