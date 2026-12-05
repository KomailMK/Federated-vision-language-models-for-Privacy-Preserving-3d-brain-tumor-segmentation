# src/generate_styled_embeddings_A4.py
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import CLIPTextModel, CLIPTokenizer

# Setup paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PREPROC_DIR = PROJECT_ROOT / "data_preproc"
CLIENTS_CSV = PROJECT_ROOT / "src" / "clients.csv"
OUT_DIR = PROJECT_ROOT / "experiments" / "A4"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_EMB_FILE = OUT_DIR / "styled_text_embeddings_A4.json"
BATCH_SIZE = 64

# Load client mapping to apply styles based on hospital
df = pd.read_csv(CLIENTS_CSV, usecols=["Subject_ID", "Partition_ID"])
case_to_client = dict(zip(df["Subject_ID"].astype(str).str.strip(), df["Partition_ID"]))


def location_3d(seg, mask=None):
    if mask is None:
        mask = seg > 0
    coords = np.nonzero(mask)
    if coords[0].size == 0:
        return "central", "mid-axial", "mid-sagittal"
    cx = float(coords[0].mean())
    cy = float(coords[1].mean())
    cz = float(coords[2].mean())
    sx, sy, sz = seg.shape
    hemi = "left" if cx < sx / 2 else "right"
    ap = "posterior" if cy < sy / 2 else "anterior"
    si = "inferior" if cz < sz / 2 else "superior"
    return hemi, ap, si


def generate_styled_caption(seg, case_id):
    client_id = int(case_to_client.get(case_id, 1))

    # Calculate exact volumes in mL using boolean masks
    fg = seg > 0
    fg_count = int(np.count_nonzero(fg))
    wt_ml = fg_count / 1000.0
    et_mask = (seg == 3) | (seg == 4)
    et_ml = int(np.count_nonzero(et_mask)) / 1000.0

    wt_size = "small" if wt_ml < 35.0 else ("moderate" if wt_ml < 75.0 else "large")
    hemi, ap, si = (
        location_3d(seg, mask=fg) if fg_count > 0 else ("central", "mid-axial", "mid-sagittal")
    )
    et_status = "present" if et_ml > 0 else "absent"

    # Apply 3 distinct clinical reporting styles simulating different hospitals
    style = client_id % 3

    if style == 0:
        # Standard Quantitative Report
        return (
            f"Brain MRI showing a {wt_size} {ap}-{si} glioma in the {hemi} hemisphere. "
            f"Whole tumor volume is {wt_ml:.1f} mL. Enhancing tumor is {et_status} "
            f"with a volume of {et_ml:.1f} mL."
        )
    elif style == 1:
        # Narrative Radiology Prose
        return (
            f"Radiological findings indicate a neoplastic lesion located predominantly in the {hemi} hemisphere, "
            f"extending {ap}ly and {si}ly. The total affected volume is approximately {wt_ml:.1f} cubic centimeters. "
            f"Post-contrast sequences reveal {et_ml:.1f} cubic centimeters of core enhancement."
        )
    else:
        # Telegraphic Clinical Shorthand (compute TC and edema only when needed)
        tc_ml = int(np.count_nonzero(et_mask | (seg == 1))) / 1000.0
        edema_ml = int(np.count_nonzero(seg == 2)) / 1000.0
        return (
            f"Dx: Glioma. Loc: {hemi} hemi, {ap}/{si}. WT_vol: {wt_ml:.1f}cc. "
            f"TC_vol: {tc_ml:.1f}cc. Enh: {et_status} ({et_ml:.1f}cc). Edema: {edema_ml:.1f}cc."
        )


device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Generating styled captions and extracting CLIP embeddings on {device}...")

case_ids = []
captions = []
captions_log = {}

for npz in sorted(PREPROC_DIR.glob("*.npz")):
    case_id = npz.stem
    with np.load(npz) as data:
        seg = data["seg"]
    text = generate_styled_caption(seg, case_id)
    case_ids.append(case_id)
    captions.append(text)
    captions_log[case_id] = text

tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
text_model = CLIPTextModel.from_pretrained("openai/clip-vit-base-patch32").eval().to(device)

embeddings = {}
with torch.inference_mode():
    for start in range(0, len(captions), BATCH_SIZE):
        batch_ids = case_ids[start : start + BATCH_SIZE]
        batch_texts = captions[start : start + BATCH_SIZE]
        inputs = tokenizer(batch_texts, return_tensors="pt", padding=True, truncation=True).to(device)
        out = text_model(**inputs)
        # Mask out padded positions so batched pooling matches single-sample mean(dim=1)
        attn_mask = inputs["attention_mask"].unsqueeze(-1).to(out.last_hidden_state.dtype)
        pooled = (out.last_hidden_state * attn_mask).sum(dim=1) / attn_mask.sum(dim=1).clamp_min(1.0)
        for cid, vec in zip(batch_ids, pooled.cpu().numpy()):
            embeddings[cid] = vec.tolist()

# Save embeddings for training
with open(OUT_EMB_FILE, "w", encoding="utf-8") as f:
    json.dump(embeddings, f)

# Save readable captions for reference
with open(OUT_DIR / "A4_styled_captions_reference.json", "w", encoding="utf-8") as f:
    json.dump(captions_log, f, indent=2)

print(f"Saved {len(embeddings)} styled embeddings to {OUT_EMB_FILE}")