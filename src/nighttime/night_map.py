import json
import numpy as np
from transformers import AutoConfig

CKPT = "Intel/dpt-large-ade"          # change to the checkpoint you actually use
MAPPING_JSON = "src/nighttime/ade_to_trainid.json"
CS_NAMES = ["road","sidewalk","building","wall","fence","pole","traffic light",
            "traffic sign","vegetation","terrain","sky","person","rider","car",
            "truck","bus","train","motorcycle","bicycle"]

def build_lut(ckpt=CKPT, path=MAPPING_JSON, verbose=True):
    cfg = AutoConfig.from_pretrained(ckpt)
    names = [cfg.id2label[i] for i in range(len(cfg.id2label))]
    mapping = {k.strip(): v for k, v in json.load(open(path)).items()}
    names_clean = [n.strip() for n in names]

    missing = [n for n in names_clean if n not in mapping]       # model names not in your table
    extra   = [k for k in mapping if k not in names_clean]       # your keys the model doesn't use
    assert len(names_clean) == 150, f"expected 150 ADE classes, got {len(names_clean)}"
    assert not missing and not extra, f"missing={missing} extra={extra}"

    lut = np.array([mapping[n] for n in names_clean], dtype=np.uint8)   # ADE index -> trainId

    unmapped = [t for t in range(19) if t not in set(lut.tolist())]
    if verbose:
        for t in range(19):
            ade = [n for n, v in zip(names, lut) if v == t]
            print(f"{t:2d} {CS_NAMES[t]:14s} <- {ade if ade else 'NOTHING'}")
        print("\nCityscapes classes with no ADE match (exclude from labels and mIoU):",
              [(t, CS_NAMES[t]) for t in unmapped])
    return lut, unmapped

if __name__ == "__main__":
    build_lut()