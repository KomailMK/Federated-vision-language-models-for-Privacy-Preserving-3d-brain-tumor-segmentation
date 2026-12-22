# src/generate_styled_embeddings_A4.py
import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.ndimage import center_of_mass
import torch
from transformers import CLIPTokenizer, CLIPTextModel

# Setup paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PREPROC_DIR = PROJECT_ROOT / "data_preproc"
CLIENTS_CSV = PROJECT_ROOT / "src" / "clients.csv"
OUT_DIR = PROJECT_ROOT / "experiments" / "A4"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_EMB_FILE = OUT_DIR / "styled_text_embeddings_A4.json"

# Load client mapping to apply styles based on hospital
df = pd.read_csv(CLIENTS_CSV)
case_to_client = dict(zip(df["Subject_ID"], df["Partition_ID"]))

def location_3d(seg):
    mask = seg > 0
    if not np.any(mask): return "central", "mid-axial", "mid-sagittal"
    cx, cy, cz = center_of_mass(mask)
    sx, sy, sz = seg.shape
    hemi = "left" if cx < sx / 2 else "right"
    ap = "posterior" if cy < sy / 2 else "anterior"
    si = "inferior" if cz < sz / 2 else "superior"
    return hemi, ap, si

def generate_styled_caption(seg, case_id):
    client_id = int(case_to_client.get(case_id, 1))
    
    # Calculate exact volumes in mL
    wt_ml = float((seg > 0).sum()) / 1000.0
    tc_ml = float(np.isin(seg, [1, 3, 4]).sum()) / 1000.0
    et_ml = float(np.isin(seg, [3, 4]).sum()) / 1000.0
    edema_ml = float((seg == 2).sum()) / 1000.0

    wt_size = "small" if wt_ml < 35.0 else ("moderate" if wt_ml < 75.0 else "large")
    hemi, ap, si = location_3d(seg)
    et_status = "present" if et_ml > 0 else "absent"

    # Apply 3 distinct clinical reporting styles simulating different hospitals
    style = client_id % 3
    
    if style == 0:
        # Standard Quantitative Report
        return (f"Brain MRI showing a {wt_size} {ap}-{si} glioma in the {hemi} hemisphere. "
                f"Whole tumor volume is {wt_ml:.1f} mL. Enhancing tumor is {et_status} "
                f"with a volume of {et_ml:.1f} mL.")
    elif style == 1:
        # Narrative Radiology Prose
        return (f"Radiological findings indicate a neoplastic lesion located predominantly in the {hemi} hemisphere, "
                f"extending {ap}ly and {si}ly. The total affected volume is approximately {wt_ml:.1f} cubic centimeters. "
                f"Post-contrast sequences reveal {et_ml:.1f} cubic centimeters of core enhancement.")
    else:
        # Telegraphic Clinical Shorthand
        return (f"Dx: Glioma. Loc: {hemi} hemi, {ap}/{si}. WT_vol: {wt_ml:.1f}cc. "
                f"TC_vol: {tc_ml:.1f}cc. Enh: {et_status} ({et_ml:.1f}cc). Edema: {edema_ml:.1f}cc.")

print("Generating styled captions and extracting CLIP embeddings...")
tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
text_model = CLIPTextModel.from_pretrained("openai/clip-vit-base-patch32").eval().to("cuda")

embeddings = {}
captions_log = {}

with torch.no_grad():
    for npz in sorted(PREPROC_DIR.glob("*.npz")):
        case_id = npz.stem
        data = np.load(npz)
        seg = data['seg']
        
        # Generate string
        text = generate_styled_caption(seg, case_id)
        captions_log[case_id] = text
        
        # Extract 512-D embedding
        inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True).to("cuda")
        out = text_model(**inputs)
        emb = out.last_hidden_state.mean(dim=1).cpu().numpy()[0]
        embeddings[case_id] = emb.tolist()

# Save embeddings for training
with open(OUT_EMB_FILE, "w") as f:
    json.dump(embeddings, f)
    
# Save readable captions for reference
with open(OUT_DIR / "A4_styled_captions_reference.json", "w") as f:
    json.dump(captions_log, f, indent=2)

print(f"Saved {len(embeddings)} styled embeddings to {OUT_EMB_FILE}")