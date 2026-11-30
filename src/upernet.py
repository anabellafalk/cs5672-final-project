# UperNet + ConvNeXt-S trained on ADE20K: the CNN reference model.
# Loads from Hugging Face the same way DPT-Large does.
import torch, torch.nn.functional as F
from transformers import AutoConfig, AutoImageProcessor, UperNetForSemanticSegmentation

NAME = "openmmlab/upernet-convnext-small"

def load_upernet(device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    processor = AutoImageProcessor.from_pretrained(NAME)
    model = UperNetForSemanticSegmentation.from_pretrained(NAME).eval().to(device)
    # check its 150 classes are in the same order as DPT's, so class numbers mean the same thing
    dpt = AutoConfig.from_pretrained("Intel/dpt-large-ade").id2label
    mine = model.config.id2label
    diff = [i for i in range(150) if dpt[i].strip().lower() != mine[i].strip().lower()]
    print(f"UperNet vs DPT label order: {len(diff)} mismatches", diff[:10])
    return processor, model, device

@torch.no_grad()
def predict_upernet(img, processor, model, device):
    """Return an (H, W) array of ADE20K class indices 0..149, like src.dpt.predict."""
    inputs = processor(images=img.convert("RGB"), return_tensors="pt").to(device)
    logits = model(**inputs).logits
    logits = F.interpolate(logits, size=img.size[::-1], mode="bilinear", align_corners=False)
    return logits.argmax(1)[0].cpu().numpy()