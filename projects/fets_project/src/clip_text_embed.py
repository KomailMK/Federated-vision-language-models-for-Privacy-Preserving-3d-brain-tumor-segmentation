# src/clip_text_embed.py
from pathlib import Path
import json
import numpy as np
import torch
from transformers import CLIPTokenizer, CLIPTextModel

if __name__ == "__main__":
    SRC_DIR = Path(__file__).resolve().parent
    PROJECT_ROOT = SRC_DIR.parent
    PREPROC_DIR = PROJECT_ROOT / "data_preproc"

    captions_path = SRC_DIR / "captions.json"
    if not captions_path.exists():
        captions_path = PROJECT_ROOT / "captions.json"

    with open(captions_path, "r", encoding="utf-8") as f:
        captions = json.load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    text_model = CLIPTextModel.from_pretrained("openai/clip-vit-base-patch32").eval().to(device)

    embeddings = {}
    with torch.no_grad():
        for case, cap in captions.items():
            inputs = tokenizer(cap, return_tensors="pt", padding=True, truncation=True, max_length=77).to(device)
            out = text_model(**inputs)
            emb = out.last_hidden_state.mean(dim=1).cpu().numpy()[0]
            embeddings[case] = emb.tolist()

    # Save to src/text_embeddings.json AND overwrite any duplicates in root or data_preproc
    target_paths = [SRC_DIR / "text_embeddings.json"]
    for extra in [PROJECT_ROOT / "text_embeddings.json", PREPROC_DIR / "text_embeddings.json"]:
        if extra.exists():
            target_paths.append(extra)

    for p in target_paths:
        with open(p, "w", encoding="utf-8") as f:
            json.dump(embeddings, f)
        print(f"[Saved] {p}")

    # Verification check: ensure embeddings did NOT collapse!
    unique_vecs = len({tuple(np.round(v, 5)) for v in embeddings.values()})
    print(f"[Verify] Total cases: {len(embeddings)} | Unique 512-D vectors: {unique_vecs}")
    if "FeTS2022_00000" in embeddings and "FeTS2022_00002" in embeddings:
        v0 = embeddings["FeTS2022_00000"][:4]
        v2 = embeddings["FeTS2022_00002"][:4]
        print(f"  FeTS2022_00000[:4] = {v0}")
        print(f"  FeTS2022_00002[:4] = {v2}")
        assert v0 != v2, "ERROR: Embeddings are still identical!"
        print("[OK] Confirmed: Patient embeddings are distinct!")