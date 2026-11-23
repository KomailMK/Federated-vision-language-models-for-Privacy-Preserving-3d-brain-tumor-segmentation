# src/synth_captions.py
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import center_of_mass

def location_3d(seg):
    """Computes Left/Right, Anterior/Posterior, and Superior/Inferior in 128x128x128 RAS space."""
    mask = seg > 0
    if not np.any(mask):
        return "central", "mid-anterior", "mid-axial"
    cx, cy, cz = center_of_mass(mask)
    sx, sy, sz = seg.shape

    hemi = "left hemisphere" if cx < sx / 2 else "right hemisphere"
    ap = "posterior" if cy < sy / 2 else "anterior"
    si = "inferior" if cz < sz / 2 else "superior"
    return hemi, ap, si

def caption_from_seg(seg):
    # In 1x1x1 mm resampled space, 1000 voxels = 1.0 mL (cm^3)
    wt_ml = float((seg > 0).sum()) / 1000.0
    tc_ml = float(np.isin(seg, [1, 3, 4]).sum()) / 1000.0
    et_ml = float(np.isin(seg, [3, 4]).sum()) / 1000.0
    edema_ml = float((seg == 2).sum()) / 1000.0

    if wt_ml < 35.0:
        wt_size = "small"
    elif wt_ml < 75.0:
        wt_size = "moderate"
    else:
        wt_size = "large"

    if et_ml == 0.0:
        enh_desc = "absent enhancing core (0.0 mL)"
    elif et_ml < 10.0:
        enh_desc = f"small enhancing core ({et_ml:.1f} mL)"
    elif et_ml < 25.0:
        enh_desc = f"moderate enhancing core ({et_ml:.1f} mL)"
    else:
        enh_desc = f"extensive enhancing core ({et_ml:.1f} mL)"

    edema_ratio = (edema_ml / wt_ml * 100.0) if wt_ml > 0 else 0.0
    edema_desc = "marked" if edema_ratio > 60.0 else ("moderate" if edema_ratio > 30.0 else "minimal")

    hemi, ap, si = location_3d(seg)

    return (
        f"Brain MRI showing a {wt_size} {ap}-{si} glioma in the {hemi}; "
        f"whole tumor {wt_ml:.1f} mL, tumor core {tc_ml:.1f} mL, "
        f"{enh_desc}, and {edema_desc} peritumoral edema ({edema_ratio:.0f}%)."
    )

if __name__ == "__main__":
    SRC_DIR = Path(__file__).resolve().parent
    PROJECT_ROOT = SRC_DIR.parent
    preproc_dir = PROJECT_ROOT / "data_preproc"

    npz_files = sorted(preproc_dir.glob("*.npz"))
    if not npz_files:
        raise FileNotFoundError(f"No .npz files found in {preproc_dir}")

    captions = {}
    for npz in npz_files:
        data = np.load(npz)
        seg = data["seg"]
        captions[npz.stem] = caption_from_seg(seg)

    # Save to src/captions.json AND project root so no stale file remains
    out_src = SRC_DIR / "captions.json"
    with open(out_src, "w", encoding="utf-8") as f:
        json.dump(captions, f, indent=2)

    out_root = PROJECT_ROOT / "captions.json"
    if out_root.exists():
        with open(out_root, "w", encoding="utf-8") as f:
            json.dump(captions, f, indent=2)

    unique_caps = len(set(captions.values()))
    print(f"[Success] Generated {len(captions)} captions ({unique_caps} unique strings).")
    for k in list(captions.keys())[:3]:
        print(f"  Sample {k}: {captions[k]}")