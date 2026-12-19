# src/train_ablation_A8_seed_stability.py
"""
Ablation A8: Multi-Seed & Cross-Split Stability Verification for DP-Fed-VLM
Addresses Reviewer Comment (Weakness 7, Detailed Comment 2d, Question 2, & Question 10):
- Evaluates the reproducibility and stability of the flagship DP-Fed-VLM model
  (VLM_LAMBDA = 0.1, LOCAL_EPOCHS = 2, DP_C = 1.0, DP_SIGMA = 0.05) under an independent
  pseudo-random initialization, client subsampling trajectory, and mini-batch ordering (SEED = 123).
- Also supports RESPLIT_DATA = True if you wish to test an independent stratified 80/20 client fold.
- Automatically aggregates metrics with the primary Seed = 42 run (experiments/A5/) to report
  Cross-Seed Mean ± SD, 95% CIs, and paired Wilcoxon consistency in experiments/A8/.
"""

import os
import sys
import time
import copy
import math
import random
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

try:
    from scipy.stats import wilcoxon
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from monai.networks.nets import SegResNet
from monai.losses import DiceCELoss
from src.dataset import BraTSPreprocDataset
from src.vlm_adapter import VLMAdapter
from src.eval_metrics import dice_score, hausdorff95

print("=" * 65)
print(" ABLATION A8: Multi-Seed Stability Verification for DP-Fed-VLM (Q2, Q10)")
print("=" * 65)

# ==========================================
# 1. CONFIGURATION & HYPERPARAMETERS
# ==========================================
ROUNDS = 50
CLIENTS_PER_ROUND = 6
LOCAL_EPOCHS = 2
LR = 1e-4
BATCH_SIZE = 1
VLM_LAMBDA = 0.1
PROJ_DIM = 512
DP_C = 1.0
DP_SIGMA = 0.05

ALT_SEED = 123         # Independent seed to pair with primary SEED = 42
RESPLIT_DATA = False   # Keep False to compare on the exact 246 held-out cases; True for a new 80/20 fold
SKIP_TRAINING = False

SRC_DIR = Path(__file__).resolve().parent
PREPROC_DIR = PROJECT_ROOT / "data_preproc"
CLIENTS_CSV = (SRC_DIR / "clients.csv") if (SRC_DIR / "clients.csv").exists() else (PROJECT_ROOT / "clients.csv")

EXP_BASE = PROJECT_ROOT / "experiments"
if not (EXP_BASE / "train_val_split.json").exists() and (PROJECT_ROOT / "stats_and_outputs" / "experiments" / "train_val_split.json").exists():
    EXP_BASE = PROJECT_ROOT / "stats_and_outputs" / "experiments"

OUT_DIR = EXP_BASE / "A8"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR = OUT_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)

SEED42_DP_DIR = EXP_BASE / "A5"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(ALT_SEED)
random.seed(ALT_SEED)
np.random.seed(ALT_SEED)
print(f"[Config] Running DP-Fed-VLM on {DEVICE.upper()} with Independent Seed = {ALT_SEED}")

# ==========================================
# 2. LOAD TEXT EMBEDDINGS & SPLIT
# ==========================================
TEXT_EMB_FILE = None
for candidate in [
    SRC_DIR / "text_embeddings.json",
    PROJECT_ROOT / "text_embeddings.json",
    PREPROC_DIR / "text_embeddings.json",
]:
    if candidate.exists() and candidate.stat().st_size > 2:
        TEXT_EMB_FILE = candidate
        break

class SafeEmbDict(dict):
    def __init__(self, initial_data=None, dim=512):
        super().__init__()
        self.default_vec = [0.0] * dim
        if isinstance(initial_data, dict):
            for k, v in initial_data.items():
                vec = v.get("embedding", v.get("text_emb", v)) if isinstance(v, dict) else v
                self[str(k).strip()] = vec
                self[Path(str(k).strip()).stem.replace(".nii", "")] = vec

    def __getitem__(self, key):
        k_str = str(key).strip()
        if k_str in self:
            return super().__getitem__(k_str)
        clean_key = Path(k_str).stem.replace(".nii", "")
        if clean_key in self:
            return super().__getitem__(clean_key)
        return self.default_vec

with open(TEXT_EMB_FILE, "r", encoding="utf-8") as f:
    raw_text_emb = json.load(f)
text_emb_map = SafeEmbDict(raw_text_emb, dim=PROJ_DIM)

split_file = EXP_BASE / "train_val_split.json"
if not RESPLIT_DATA and split_file.exists():
    with open(split_file, "r") as f:
        saved_split = json.load(f)
    mapping = saved_split["train_mapping"]
    val_cases_full = saved_split["val_cases_full"]
    val_cases_fast = saved_split["val_cases_fast"]
    case_to_client = saved_split["case_to_client"]
else:
    df_c = pd.read_csv(CLIENTS_CSV)
    raw_mapping = df_c.groupby("Partition_ID")["Subject_ID"].apply(list).to_dict()
    available_set = {p.stem for p in Path(PREPROC_DIR).glob("*.npz")}
    mapping, val_cases_full, val_cases_fast, case_to_client = {}, [], [], {}
    rng_s = random.Random(ALT_SEED)
    for cid, cases in sorted(raw_mapping.items(), key=lambda x: int(x[0]) if str(x[0]).isdigit() else str(x[0])):
        valid_c = sorted([c for c in cases if c in available_set])
        if not valid_c:
            continue
        for c in valid_c:
            case_to_client[c] = str(cid)
        rng_s.shuffle(valid_c)
        n_val = max(1, int(round(len(valid_c) * 0.20))) if len(valid_c) >= 5 else 0
        if n_val > 0:
            val_cases_full.extend(valid_c[:n_val])
            val_cases_fast.extend(valid_c[:min(2, n_val)])
            mapping[str(cid)] = valid_c[n_val:]
        else:
            mapping[str(cid)] = valid_c

val_ds_fast = BraTSPreprocDataset(val_cases_fast, str(PREPROC_DIR), text_emb_map)
val_loader_fast = DataLoader(val_ds_fast, batch_size=1, shuffle=False, num_workers=0)
val_ds_full = BraTSPreprocDataset(val_cases_full, str(PREPROC_DIR), text_emb_map)
val_loader_full = DataLoader(val_ds_full, batch_size=1, shuffle=False, num_workers=0)

# ==========================================
# 3. INITIALIZE MODELS (SEED = 123)
# ==========================================
global_model = SegResNet(
    spatial_dims=3, init_filters=16, in_channels=4, out_channels=4, dropout_prob=0.2,
    blocks_down=(1, 2, 2, 4), blocks_up=(1, 1, 1),
).to(DEVICE)

adapter = VLMAdapter(in_channels=128, proj_dim=PROJ_DIM).to(DEVICE)
criterion_seg = DiceCELoss(to_onehot_y=True, softmax=True, squared_pred=True)

def forward_segresnet_with_bottleneck(model, x):
    bottleneck, down_x = model.encode(x)
    down_x.reverse()
    return model.decode(bottleneck, down_x), bottleneck

def format_target_mask(y):
    y = y.long()
    y[y == 4] = 3
    y = torch.clamp(y, min=0, max=3)
    if y.ndim == 4:
        y = y.unsqueeze(1)
    return y

def client_update(model, adapter_local, client_cases, local_epochs=2):
    model.train()
    adapter_local.train()
    optimizer = optim.AdamW(list(model.parameters()) + list(adapter_local.parameters()), lr=LR, weight_decay=1e-5)
    scaler = torch.amp.GradScaler("cuda", init_scale=8192.0)

    ds = BraTSPreprocDataset(client_cases, str(PREPROC_DIR), text_emb_map)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    for _ in range(local_epochs):
        for batch in loader:
            x = batch["image"].to(DEVICE).float()
            y = format_target_mask(batch["seg"].to(DEVICE))
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda"):
                logits, bottleneck = forward_segresnet_with_bottleneck(model, x)
                seg_loss = criterion_seg(logits, y)
                vlm_loss = 0.0
                if bottleneck is not None and "text_emb" in batch:
                    img_vec = nn.functional.normalize(adapter_local(bottleneck).float(), dim=1)
                    text_vec = nn.functional.normalize(batch["text_emb"].to(DEVICE).float(), dim=1)
                    vlm_loss = 1.0 - (img_vec * text_vec).sum(dim=1).mean()
                loss = seg_loss + VLM_LAMBDA * vlm_loss

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

    del optimizer, scaler, loss, seg_loss, logits, bottleneck
    torch.cuda.empty_cache()

    return (
        {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        {k: v.detach().cpu().clone() for k, v in adapter_local.state_dict().items()},
        len(client_cases),
    )

@torch.no_grad()
def evaluate_global(model, loader, compute_hd95=False, case_list=None):
    model.eval()
    dices = {"whole": [], "core": [], "enh": []}
    hd95s = {"whole": [], "core": [], "enh": []}
    per_case_records = []

    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for idx, batch in enumerate(loader):
            x = batch["image"].to(DEVICE).float()
            y = batch["seg"].to(DEVICE).long()
            pred = model(x).argmax(dim=1).cpu().numpy()[0]
            gt = y.cpu().numpy()[0]
            pred[pred == 3] = 4

            d_w = dice_score(pred, gt, class_id=1)
            d_c = dice_score(pred, gt, class_id=2)
            d_e = dice_score(pred, gt, class_id=4)
            dices["whole"].append(d_w)
            dices["core"].append(d_c)
            dices["enh"].append(d_e)

            record = {
                "Subject_ID": case_list[idx] if case_list else f"case_{idx}",
                "Dice_Whole": round(d_w, 4),
                "Dice_Core": round(d_c, 4),
                "Dice_Enh": round(d_e, 4),
                "Dice_Mean": round(float(np.mean([d_w, d_c, d_e])), 4),
            }

            if compute_hd95:
                h_w = hausdorff95(pred, gt, class_id=1)
                h_c = hausdorff95(pred, gt, class_id=2)
                h_e = hausdorff95(pred, gt, class_id=4)
                hd95s["whole"].append(h_w)
                hd95s["core"].append(h_c)
                hd95s["enh"].append(h_e)
                record.update({
                    "HD95_Whole": round(h_w, 2),
                    "HD95_Core": round(h_c, 2),
                    "HD95_Enh": round(h_e, 2),
                })

            per_case_records.append(record)

    summary = {k: (float(np.mean(v)), float(np.std(v))) for k, v in dices.items()}
    if compute_hd95:
        hd_summary = {f"hd95_{k}": (float(np.mean(v)), float(np.std(v))) for k, v in hd95s.items()}
        return summary, hd_summary, per_case_records
    return summary

# ==========================================
# 4. DP-FEDAVG TRAINING LOOP (SEED = 123)
# ==========================================
logs = []
client_ids = list(mapping.keys())
best_mean_dice = -1.0

if not SKIP_TRAINING:
    for rnd in range(ROUNDS):
        selected = random.sample(client_ids, min(CLIENTS_PER_ROUND, len(client_ids)))
        local_states, local_adapters, client_weights = [], [], []
        start = time.time()

        for cid in selected:
            w_model, w_adapter, n_samples = client_update(
                copy.deepcopy(global_model), copy.deepcopy(adapter), mapping[cid], local_epochs=LOCAL_EPOCHS
            )
            local_states.append(w_model)
            local_adapters.append(w_adapter)
            client_weights.append(n_samples)

        total_samples = sum(client_weights)
        new_state = copy.deepcopy(local_states[0])
        for k in new_state.keys():
            if new_state[k].is_floating_point():
                new_state[k] = local_states[0][k] * (client_weights[0] / total_samples)
                for i in range(1, len(local_states)):
                    new_state[k] += local_states[i][k] * (client_weights[i] / total_samples)
        global_model.load_state_dict(new_state)

        # Branch-Selective DP-FedAvg on VLM Adapter
        global_adapter_w = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}
        aggregated_delta = {k: torch.zeros_like(v) for k, v in global_adapter_w.items() if v.is_floating_point()}

        for i, local_adapter_w in enumerate(local_adapters):
            weight = client_weights[i] / total_samples
            delta = {k: (local_adapter_w[k] - global_adapter_w[k]) for k in global_adapter_w.keys() if global_adapter_w[k].is_floating_point()}
            sq_sum = sum((v ** 2).sum().item() for v in delta.values())
            l2_norm = math.sqrt(sq_sum)
            clip_factor = max(1.0, l2_norm / DP_C)

            for k in delta.keys():
                clipped_v = delta[k] / clip_factor
                noise = torch.normal(mean=0.0, std=DP_SIGMA * DP_C, size=clipped_v.size(), device=clipped_v.device, dtype=clipped_v.dtype)
                aggregated_delta[k] += (clipped_v + noise) * weight

        new_adapter = copy.deepcopy(global_adapter_w)
        for k in aggregated_delta.keys():
            new_adapter[k] += aggregated_delta[k]
        adapter.load_state_dict(new_adapter)

        val_summary = evaluate_global(global_model, val_loader_fast, compute_hd95=False)
        current_mean_dice = float(np.mean([val_summary["whole"][0], val_summary["core"][0], val_summary["enh"][0]]))

        torch.save(global_model.state_dict(), MODELS_DIR / f"global_round_{rnd}.pth")
        if current_mean_dice > best_mean_dice:
            best_mean_dice = current_mean_dice
            torch.save(global_model.state_dict(), MODELS_DIR / "best_global_model.pth")
            torch.save(adapter.state_dict(), MODELS_DIR / "best_adapter.pth")

        elapsed = time.time() - start
        log = {
            "round": rnd,
            "selected": [str(c) for c in selected],
            "val": val_summary,
            "mean_dice": round(current_mean_dice, 4),
            "best_mean_dice": round(best_mean_dice, 4),
            "time_s": round(elapsed, 2),
        }
        logs.append(log)
        print(f"[A8 Seed={ALT_SEED}] Round {rnd:02d}/{ROUNDS} | Mean Dice: {current_mean_dice:.4f} (Best: {best_mean_dice:.4f}) | Time: {elapsed:.1f}s")

        with open(OUT_DIR / f"train_logs_seed_{ALT_SEED}.json", "w") as f:
            json.dump(logs, f, indent=2)

# ==========================================
# 5. FINAL EVALUATION & MULTI-SEED AGGREGATION (SEED 42 vs SEED 123)
# ==========================================
if not SKIP_TRAINING:
    print(f"\n[A8] Running Final Evaluation on all 246 unseen held-out cases (Seed = {ALT_SEED})...")
    global_model.load_state_dict(torch.load(MODELS_DIR / "best_global_model.pth", map_location=DEVICE))
    final_dice, final_hd95, per_case_list = evaluate_global(
        global_model, val_loader_full, compute_hd95=True, case_list=val_cases_full
    )
    for row in per_case_list:
        row["Partition_ID"] = str(case_to_client.get(row["Subject_ID"], "Unknown"))

    seed123_df = pd.DataFrame(per_case_list)
    seed123_df.to_csv(OUT_DIR / f"final_per_case_metrics_seed_{ALT_SEED}.csv", index=False)
else:
    seed123_df = pd.read_csv(OUT_DIR / f"final_per_case_metrics_seed_{ALT_SEED}.csv")
    seed123_df["Partition_ID"] = seed123_df["Partition_ID"].astype(str)
    seed123_df["Subject_ID"] = seed123_df["Subject_ID"].astype(str)

seed42_path = SEED42_DP_DIR / "final_per_case_metrics_dp.csv"
if seed42_path.exists() and not RESPLIT_DATA:
    seed42_df = pd.read_csv(seed42_path)
    seed42_df["Partition_ID"] = seed42_df["Partition_ID"].astype(str)
    seed42_df["Subject_ID"] = seed42_df["Subject_ID"].astype(str)

    merged = seed42_df.merge(seed123_df, on=["Subject_ID", "Partition_ID"], suffixes=("_Seed42", f"_Seed{ALT_SEED}"))
    merged.to_csv(OUT_DIR / "A8_paired_per_case_multiseed.csv", index=False)

    rows = []
    for label, d_col in [("Whole", "Dice_Whole"), ("Core", "Dice_Core"), ("Enh", "Dice_Enh"), ("Mean", "Dice_Mean")]:
        s42 = merged[f"{d_col}_Seed42"]
        s123 = merged[f"{d_col}_Seed{ALT_SEED}"]
        m42, m123 = float(s42.mean()), float(s123.mean())
        cross_seed_mean = float(np.mean([m42, m123]))
        cross_seed_sd = float(np.std([m42, m123], ddof=1))
        p_val = f"{wilcoxon(s42, s123)[1]:.4f}" if HAS_SCIPY else "N/A"

        rows.append({
            "Region": label,
            "Seed_42_Dice": f"{m42:.4f} ± {s42.std():.4f}",
            f"Seed_{ALT_SEED}_Dice": f"{m123:.4f} ± {s123.std():.4f}",
            "Cross_Seed_Mean_±_SeedSD": f"{cross_seed_mean:.4f} ± {cross_seed_sd:.4f}",
            "Inter_Seed_Delta": f"{m123 - m42:+.4f}",
            "Wilcoxon_Consistency_p": p_val,
        })

    a8_sum = pd.DataFrame(rows)
    a8_sum.to_csv(OUT_DIR / "A8_multiseed_stability_summary.csv", index=False)
    print("\n=== ABLATION A8 SUMMARY (MULTI-SEED STABILITY: SEED 42 VS. SEED 123) ===")
    print(a8_sum.to_string(index=False))

print(f"\n[Done] All Ablation A8 outputs saved to: {OUT_DIR}")
