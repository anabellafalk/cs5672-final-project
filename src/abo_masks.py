"""Make ground-truth masks for the ABO photos.

A background-removal model finds the object in each photo; those pixels get
the product's ADE20K class. Saved in the same format as ADE20K masks:
0 = background, (ade_class_id + 1) = object.

Outputs:
  - {DRIVE_DIR}/abo/masks/<spin_id>_v<view>.png
  - adds fg_frac (fraction of the photo that is object) to outputs/abo_samples.csv
"""
import os

import numpy as np
import pandas as pd
from PIL import Image
from rembg import new_session, remove
from tqdm import tqdm

from src.config import DRIVE_DIR, OUTPUTS

IMG_DIR = f"{DRIVE_DIR}/abo/images"
MASK_DIR = f"{DRIVE_DIR}/abo/masks"


def main():
    df = pd.read_csv(f"{OUTPUTS}/abo_samples.csv")
    os.makedirs(MASK_DIR, exist_ok=True)
    session = new_session("isnet-general-use")

    fracs = []
    for r in tqdm(df.itertuples(), total=len(df), desc="masking"):
        img = Image.open(f"{IMG_DIR}/{r.image_file}").convert("RGB")
        fg = np.array(remove(img, session=session, only_mask=True)) > 127
        label = np.where(fg, r.ade_class_id + 1, 0).astype(np.uint8)
        Image.fromarray(label).save(f"{MASK_DIR}/{r.image_file[:-4]}.png")
        fracs.append(round(float(fg.mean()), 4))

    df["fg_frac"] = fracs
    df.to_csv(f"{OUTPUTS}/abo_samples.csv", index=False)
    bad = df[(df.fg_frac < 0.02) | (df.fg_frac > 0.95)]
    print(f"{len(df)} masks saved; {len(bad)} look suspicious (object <2% or >95% of photo)")
    print(bad[["image_file", "abo_type", "fg_frac"]].head(10))


if __name__ == "__main__":
    main()