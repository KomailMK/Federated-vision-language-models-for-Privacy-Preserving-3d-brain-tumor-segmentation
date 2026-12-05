# src/generate_styled_embeddings_A4.py
import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from transformers import CLIPTextModel, CLIPTokenizer

# Default paths & constants
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PREPROC_DIR = PROJECT_ROOT / "data_preproc"
CLIENTS_CSV = PROJECT_ROOT / "src" / "clients.csv"
OUT_DIR = PROJECT_ROOT / "experiments" / "A4"
DEFAULT_MODEL = "openai/clip-vit-base-patch32"
DEFAULT_BATCH_SIZE = 64


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate A4 heterogeneous styled captions and CLIP text embeddings."
    )
    parser.add_argument("--preproc-dir", type=Path, default=PREPROC_DIR, help="Directory with preprocessed .npz files.")
    parser.add_argument("--clients-csv", type=Path, default=CLIENTS_CSV, help="CSV mapping Subject_ID to Partition_ID.")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR, help="Output directory for A4 embeddings and captions.")
    parser.add_argument("--model-name", type=str, default=DEFAULT_MODEL, help="Hugging Face CLIP text model identifier.")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Batch size for CLIP text encoding.")
    parser.add_argument("--device", type=str, default=None, help="Torch device (default: cuda if available else cpu).")
    return parser.parse_args()


def load_client_mapping(clients_csv: Path) -> Dict[str, int]:
    if not clients_csv.is_file():
        raise FileNotFoundError(f"Clients mapping CSV not found: {clients_csv}")
    df = pd.read_csv(clients_csv, usecols=["Subject_ID", "Partition_ID"])
    return {
        str(sid).strip(): int(pid)
        for sid, pid in zip(df["Subject_ID"], df["Partition_ID"])
    }


def location_3d(seg: np.ndarray, mask: Optional[np.ndarray] = None) -> Tuple[str, str, str]:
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


def generate_styled_caption(
    seg: np.ndarray,
    case_id: str,
    case_to_client: Dict[str, int],
) -> str:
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


def extract_clip_embeddings(
    case_ids: List[str],
    captions: List[str],
    model_name: str,
    device: str,
    batch_size: int,
) -> Dict[str, List[float]]:
    tokenizer = CLIPTokenizer.from_pretrained(model_name)
    text_model = CLIPTextModel.from_pretrained(model_name).eval().to(device)

    embeddings: Dict[str, List[float]] = {}
    with torch.inference_mode():
        for start in range(0, len(captions), batch_size):
            batch_ids = case_ids[start : start + batch_size]
            batch_texts = captions[start : start + batch_size]
            inputs = tokenizer(batch_texts, return_tensors="pt", padding=True, truncation=True).to(device)
            out = text_model(**inputs)
            # Mask out padded positions so batched pooling matches single-sample mean(dim=1)
            attn_mask = inputs["attention_mask"].unsqueeze(-1).to(out.last_hidden_state.dtype)
            pooled = (out.last_hidden_state * attn_mask).sum(dim=1) / attn_mask.sum(dim=1).clamp_min(1.0)
            for cid, vec in zip(batch_ids, pooled.cpu().numpy()):
                embeddings[cid] = vec.tolist()
    return embeddings


def main() -> None:
    args = parse_args()
    if args.batch_size <= 0:
        raise ValueError(f"--batch-size must be positive, got {args.batch_size}")
    if not args.preproc_dir.is_dir():
        raise FileNotFoundError(f"Preprocessed directory not found: {args.preproc_dir}")

    npz_files = sorted(args.preproc_dir.glob("*.npz"))
    if not npz_files:
        raise FileNotFoundError(f"No .npz files found in {args.preproc_dir}")

    case_to_client = load_client_mapping(args.clients_csv)
    device = args.device if args.device is not None else ("cuda" if torch.cuda.is_available() else "cpu")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_emb_file = args.out_dir / "styled_text_embeddings_A4.json"
    out_cap_file = args.out_dir / "A4_styled_captions_reference.json"

    print(f"Generating styled captions and extracting CLIP embeddings for {len(npz_files)} cases on {device}...")

    case_ids: List[str] = []
    captions: List[str] = []
    captions_log: Dict[str, str] = {}

    for npz in npz_files:
        case_id = npz.stem
        with np.load(npz) as data:
            seg = data["seg"]
        text = generate_styled_caption(seg, case_id, case_to_client)
        case_ids.append(case_id)
        captions.append(text)
        captions_log[case_id] = text

    embeddings = extract_clip_embeddings(
        case_ids=case_ids,
        captions=captions,
        model_name=args.model_name,
        device=device,
        batch_size=args.batch_size,
    )

    with open(out_emb_file, "w", encoding="utf-8") as f:
        json.dump(embeddings, f)

    with open(out_cap_file, "w", encoding="utf-8") as f:
        json.dump(captions_log, f, indent=2)

    print(f"Saved {len(embeddings)} styled embeddings to {out_emb_file}")


if __name__ == "__main__":
    main()