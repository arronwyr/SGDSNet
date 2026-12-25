"""Single-slice PNG inference using the preprocessing used for cohort evaluation."""
from pathlib import Path
import hashlib
import json
import cv2
import numpy as np
from PIL import Image
import torch
from .model import SGDSNet

CLINICAL_FIELDS = (
    "age", "gender", "duration", "livestock", "tb", "tumor_hx", "trauma", "hormone",
    "wbc", "neu_pct", "lym", "lym_pct", "esr", "crp", "pct", "alp")
CLASS_NAMES = (
    "Brucellosis", "Nonspecific infection", "Spinal tuberculosis",
    "Osteoporotic vertebral compression fracture", "Malignant tumor", "Benign tumor",
    "Degenerative endplate changes", "Schmorl's node", "Normal", "Other")
ROOT = Path(__file__).resolve().parents[1]


def normalize_clinical(values):
    """Normalize raw variables. JSON null uses the trained missing-value embeddings."""
    missing = set(CLINICAL_FIELDS) - set(values)
    unknown = set(values) - set(CLINICAL_FIELDS)
    if missing or unknown:
        raise ValueError(f"Clinical keys: missing={sorted(missing)}, unknown={sorted(unknown)}; "
                         "use null for unavailable variables")
    raw = []
    for key in CLINICAL_FIELDS:
        value = values[key]
        if value is not None and (not isinstance(value, (int, float)) or np.isinf(value)):
            raise ValueError(f"Invalid numeric value for {key}")
        raw.append(np.nan if value is None else value)
    x = np.asarray(raw, dtype=np.float64)
    for i in (1, 3, 4, 5, 6, 7):
        if not np.isnan(x[i]) and x[i] not in (0, 1):
            raise ValueError(f"{CLINICAL_FIELDS[i]} must be 0, 1 or null")
    if not np.isnan(x[2]) and x[2] < 0:
        raise ValueError("duration must be nonnegative days")
    x[0] = np.clip(x[0], 0, 100) / 100.0
    x[2] = np.log1p(x[2]) / np.log1p(30)
    for i in (9, 11):
        if x[i] > 100:
            x[i] = x[i] / 10
        x[i] = x[i] / 100.0
    for key, low, high in (("wbc", 3.5, 9.5), ("lym", 1.1, 3.2),
                           ("alp", 40, 150), ("crp", 0, 8), ("esr", 0, 20)):
        i = CLINICAL_FIELDS.index(key)
        x[i] = (np.log1p(np.clip(x[i], 0, None)) - np.log1p(low)) / (
            np.log1p(high) - np.log1p(low) + 1e-8)
    x[14] = np.log1p(np.clip(x[14], 0, None)) / 2.0
    return torch.from_numpy(x.astype(np.float32)).unsqueeze(0)


def read_rgb(image=None, t1=None, t2=None, t2fs=None):
    if image is not None:
        if any(p is not None for p in (t1, t2, t2fs)):
            raise ValueError("Use either one RGB input or three grayscale inputs")
        with Image.open(image) as im:
            if im.mode != "RGB":
                raise ValueError("Composite input must be RGB: R=T1, G=T2, B=T2-FS")
            return np.asarray(im, dtype=np.float32) / 255.0
    if any(p is None for p in (t1, t2, t2fs)):
        raise ValueError("Supply --image, or all of --t1, --t2, --t2fs")
    channels = []
    for path in (t1, t2, t2fs):
        with Image.open(path) as im:
            if im.mode != "L":
                raise ValueError("Sequence inputs must be 8-bit grayscale PNGs")
            channels.append(np.asarray(im, dtype=np.float32) / 255.0)
    if len({x.shape for x in channels}) != 1:
        raise ValueError("All sequences must be aligned and have the same dimensions")
    return np.stack(channels, axis=-1)


def image_tensors(rgb):
    high = cv2.resize(rgb, (512, 512), interpolation=cv2.INTER_LINEAR)
    low = cv2.resize(high, (256, 256), interpolation=cv2.INTER_LINEAR)
    def tensor(x):
        return torch.from_numpy(x).permute(2, 0, 1).contiguous().unsqueeze(0)
    return tensor(low), tensor(high)


class Predictor:
    def __init__(self, weights=None, device="auto"):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        weights = Path(weights) if weights is not None else ROOT / "weights/sgdsnet.pth"
        if not weights.is_file():
            raise FileNotFoundError(f"Weights not found: {weights}. Run python download_weights.py")
        manifest = json.loads((ROOT / "weights/manifest.json").read_text(encoding="utf-8"))
        if weights.resolve() == (ROOT / "weights/sgdsnet.pth").resolve():
            with weights.open("rb") as handle:
                digest = hashlib.file_digest(handle, "sha256").hexdigest()
            if digest != manifest["sha256"]:
                raise ValueError("Checkpoint checksum does not match weights/manifest.json")
        self.model = SGDSNet()
        self.model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def predict(self, clinical, *, image=None, t1=None, t2=None, t2fs=None):
        low, high = image_tensors(read_rgb(image=image, t1=t1, t2=t2, t2fs=t2fs))
        values = normalize_clinical(clinical)
        out = self.model(low.to(self.device), values.to(self.device),
                         roi_source=high.to(self.device), return_details=True)
        probability = out["logits"].softmax(1)[0].cpu().tolist()
        focal = out["focal_logits"].softmax(1)[0].cpu().tolist()
        systemic = out["systemic_logits"].softmax(1)[0].cpu().tolist()
        pred = int(np.argmax(probability))
        return dict(class_index=pred, class_name=CLASS_NAMES[pred],
                    probabilities={str(i): float(p) for i, p in enumerate(probability)},
                    focal_probabilities=dict(zip(("6", "7", "8", "out_of_scope"), focal)),
                    systemic_probabilities=dict(zip(("0", "1", "2", "3", "4", "5", "out_of_scope"), systemic)))
