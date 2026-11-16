import json, numpy as np
from PIL import Image
from src.config import ADE_ROOT, OUTPUTS, NUM_CLASSES
from src.dpt import load_dpt, predict

def main(n=20):
    processor, model, device = load_dpt()
    subset = json.load(open(f"{OUTPUTS}/subset_ids.json"))
    conf = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)

    for img_id in subset[:n]:
        img = Image.open(f"{ADE_ROOT}/images/validation/{img_id}.jpg").convert("RGB")
        gt = np.array(Image.open(f"{ADE_ROOT}/annotations/validation/{img_id}.png")).astype(np.int64) - 1
        pred = predict(img, processor, model, device)
        valid = gt >= 0
        conf += np.bincount(NUM_CLASSES * gt[valid] + pred[valid],
                            minlength=NUM_CLASSES**2).reshape(NUM_CLASSES, NUM_CLASSES)

    inter = np.diag(conf)
    union = conf.sum(0) + conf.sum(1) - inter
    iou = inter[union > 0] / union[union > 0]
    print(f"device: {device}")
    print(f"mIoU: {iou.mean()*100:.1f}%   pixel accuracy: {inter.sum()/conf.sum()*100:.1f}%")

if __name__ == "__main__":
    main()
