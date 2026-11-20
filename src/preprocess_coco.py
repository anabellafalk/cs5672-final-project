import os
import numpy as np
from PIL import Image
from pycocotools.coco import COCO

# Paths
DATA_DIR = "/Users/anabellafalk/fiftyone/coco-2017/validation/data"
ANN_FILE = "/Users/anabellafalk/fiftyone/coco-2017/raw/instances_val2017.json"
OUTPUT_DIR = "./coco_occluders"

OCCLUDER_TYPES = ["bed", "person", "dining table", "chair", "car", "couch", 
                  "sink", "refrigerator", "toilet", "book", "bench", "laptop", 
                  "boat", "bus", "truck", "airplane", "bottle", "oven", 
                  "sports ball", "banana", "apple", "sandwich", "orange", 
                  "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", 
                  "microwave", "bird", "cat", "dog", "horse", "sheep", "cow", 
                  "elephant", "bear", "zebra", "giraffe", "bicycle", "vase", 
                  "traffic light", "clock", "handbag", "backpack"]


os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load annotations
coco = COCO(ANN_FILE)

# Only use categories that exist in the COCO instance annotations
available_categories = {
    cat["name"] for cat in coco.loadCats(coco.getCatIds())
}

selected_categories = set(OCCLUDER_TYPES) & available_categories

print("Selected categories:", sorted(selected_categories))
print("Unavailable categories:",
      sorted(set(OCCLUDER_TYPES) - available_categories))

# Create filename -> image metadata lookup
image_info = coco.loadImgs(coco.getImgIds())
image_info_by_filename = {
    img["file_name"]: img for img in image_info
}

# Extraction settings
MIN_OBJECT_PIXELS = 100
EDGE_MARGIN = 5  # Pixels from image boundary

saved_count = 0

# Iterate through downloaded images
for image_file in os.listdir(DATA_DIR):

    if not image_file.lower().endswith((".jpg", ".jpeg", ".png")):
        continue

    if image_file not in image_info_by_filename:
        continue

    info = image_info_by_filename[image_file]
    image_id = info["id"]

    # Load original RGB image
    image_path = os.path.join(DATA_DIR, image_file)
    image = np.array(Image.open(image_path).convert("RGB"))

    height, width = image.shape[:2]

    # Get annotations for this image
    ann_ids = coco.getAnnIds(imgIds=[image_id])
    annotations = coco.loadAnns(ann_ids)

    for ann in annotations:

        # Exclude crowd annotations
        if ann.get("iscrowd", 0) != 0:
            continue

        category = coco.loadCats([ann["category_id"]])[0]["name"]

        # Keep only requested categories
        if category not in selected_categories:
            continue

        # Generate full-image binary mask
        mask = coco.annToMask(ann).astype(bool)

        # Skip empty masks
        if not mask.any():
            continue

        # Find object bounding box
        ys, xs = np.where(mask)

        x_min, x_max = xs.min(), xs.max()
        y_min, y_max = ys.min(), ys.max()

        # Exclude objects too close to image boundaries
        if (
            x_min < EDGE_MARGIN or
            y_min < EDGE_MARGIN or
            x_max >= width - EDGE_MARGIN or
            y_max >= height - EDGE_MARGIN
        ):
            continue

        # Exclude very small objects
        if mask.sum() < MIN_OBJECT_PIXELS:
            continue

        # Crop RGB image and segmentation mask
        object_rgb = image[y_min:y_max+1, x_min:x_max+1]
        object_mask = mask[y_min:y_max+1, x_min:x_max+1]

        # Save RGB crop, binary mask, and metadata
        output_path = os.path.join(
            OUTPUT_DIR,
            f"object_{ann['id']}.npz"
        )

        np.savez_compressed(
            output_path,
            image=object_rgb.astype(np.uint8),
            mask=object_mask.astype(np.uint8),
            category=category,
            category_id=ann["category_id"],
            annotation_id=ann["id"],
            source_image=image_file,
            bbox=np.array([x_min, y_min, x_max, y_max])
        )

        saved_count += 1

print(f"Saved {saved_count} objects to {OUTPUT_DIR}")
