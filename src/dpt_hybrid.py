# DPT-Hybrid (ADE20K) from the authors' original repo (isl-org/DPT).
# Hugging Face has no Hybrid segmentation checkpoint, so we load the original weights.
import os, subprocess, sys, urllib.request
import numpy as np, torch, torch.nn.functional as F

DPT_DIR = os.environ.get("DPT_DIR", "/tmp/DPT")
OLD_TIMM = "/tmp/oldtimm"   # the repo was written for timm 0.4.x; kept separate from the main install
WEIGHTS = "dpt_hybrid-ade20k-53898607.pt"
WEIGHTS_URL = f"https://github.com/intel-isl/DPT/releases/download/1_0/{WEIGHTS}"

def _setup():
    if not os.path.exists(DPT_DIR):
        subprocess.run(["git", "clone", "-q", "https://github.com/isl-org/DPT.git", DPT_DIR], check=True)
    if not os.path.exists(OLD_TIMM):
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps",
                        "--target", OLD_TIMM, "timm==0.4.12"], check=True)
    w = f"{DPT_DIR}/weights/{WEIGHTS}"
    if not os.path.exists(w):
        os.makedirs(os.path.dirname(w), exist_ok=True)
        print("downloading Hybrid weights (~500 MB)...")
        urllib.request.urlretrieve(WEIGHTS_URL, w)
    for p in (DPT_DIR, OLD_TIMM):
        if p not in sys.path:
            sys.path.insert(0, p)
    return w

def load_hybrid(device=None):
    w = _setup()
    from dpt.models import DPTSegmentationModel
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = DPTSegmentationModel(150, path=w, backbone="vitb_rn50_384").eval().to(device)
    return model, device

def _size(h, w, target=480, multiple=32):
    # the original repo's "minimal" resize: keep aspect ratio, use the scale closest to 1,
    # round both sides to a multiple of 32
    sh, sw = target / h, target / w
    s = sw if abs(1 - sw) < abs(1 - sh) else sh
    return (max(multiple, round(h * s / multiple) * multiple),
            max(multiple, round(w * s / multiple) * multiple))

@torch.no_grad()
def predict_hybrid(img, model, device):
    """Return an (H, W) array of ADE20K class indices 0..149, like src.dpt.predict."""
    x = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    h, w = x.shape[:2]
    t = torch.from_numpy(x).permute(2, 0, 1)[None]
    t = F.interpolate(t, size=_size(h, w), mode="bicubic", align_corners=False)
    t = ((t - 0.5) / 0.5).to(device)
    out = model(t)
    out = F.interpolate(out, size=(h, w), mode="bicubic", align_corners=False)
    return out.argmax(1)[0].cpu().numpy()