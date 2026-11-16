import torch
from transformers import DPTImageProcessor, DPTForSemanticSegmentation
from src.config import MODEL_NAME

def load_dpt(device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    processor = DPTImageProcessor.from_pretrained(MODEL_NAME)
    model = DPTForSemanticSegmentation.from_pretrained(MODEL_NAME).to(device).eval()
    return processor, model, device

@torch.no_grad()
def predict(img, processor, model, device):
    # img: PIL RGB image -> (H, W) numpy array of class ids 0-149
    inputs = processor(images=img, return_tensors="pt").to(device)
    logits = model(**inputs).logits
    logits = torch.nn.functional.interpolate(
        logits, size=(img.height, img.width), mode="bilinear", align_corners=False)
    return logits.argmax(1)[0].cpu().numpy()
