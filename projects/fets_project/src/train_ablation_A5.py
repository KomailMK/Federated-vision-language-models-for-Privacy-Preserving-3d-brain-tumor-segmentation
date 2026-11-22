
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

print("="*60)
print(" ABLATION A5: DP-FedAvg on VLM Adapter Updates")
print("="*60)

# ==========================================
# 1. CONFIGURATION & HYPERPARAMETERS
# ==========================================
ROUNDS = 50
CLIENTS_PER_ROUND = 6
LOCAL_EPOCHS = 2 # Adjust according to prefrence
LR = 1e-4
BATCH_SIZE = 1
VLM_LAMBDA = 0.1 # Weight for VLM loss in total loss computation, adjust the value if needed ( default: 0.1, higher values increase the influence of VLM loss)
PROJ_DIM = 512

# Differential Privacy Parameters
DP_C = 1.0       # Max L2 norm for clipping client updates
DP_SIGMA = 0.05  # Noise multiplier

print(f"[Config] Rounds: {ROUNDS}, Clients/Round: {CLIENTS_PER_ROUND}, Epochs: {LOCAL_EPOCHS}")
print(f"[Config] VLM Lambda: {VLM_LAMBDA}, DP Clipping Norm (C): {DP_C}, DP Noise (Sigma): {DP_SIGMA}")

SRC_DIR = Path(__file__).resolve().parent
PREPROC_DIR = PROJECT_ROOT / "data_preproc"
CLIENTS_CSV = (SRC_DIR / "clients.csv") if (SRC_DIR / "clients.csv").exists() else (PROJECT_ROOT / "clients.csv")

OUT_DIR = PROJECT_ROOT / "experiments" / "A5"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR = OUT_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)

# Baseline for comparison (standard A2 Trainable run)
BASELINE_RUN_DIR = PROJECT_ROOT / "experiments" / f"run_lambda_{VLM_LAMBDA}_ep_{LOCAL_EPOCHS}"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42
torch.manual_seed(SEED)
random.seed(SEED)
np.random.seed(SEED)
print(f"[Info] Running on device: {DEVICE.upper()} with Seed: {SEED}")

# ==========================================
# 2. LOAD TEXT EMBEDDINGS (STANDARD TEMPLATE)
# ==========================================
print("[Info] Searching for text embeddings...")
TEXT_EMB_FILE = None
for candidate in [
    SRC_DIR / "text_embeddings.json",
    PROJECT_ROOT / "text_embeddings.json",
    PREPROC_DIR / "text_embeddings.json",
]:
    if candidate.exists() and candidate.stat().st_size > 2:
        TEXT_EMB_FILE = candidate
        break

if TEXT_EMB_FILE is None:
    raise FileNotFoundError(f"Could not find text_embeddings.json.")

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
        if k_str in self: return super().__getitem__(k_str)
        clean_key = Path(k_str).stem.replace(".nii", "")
        if clean_key in self: return super().__getitem__(clean_key)
        return self.default_vec

with open(TEXT_EMB_FILE, "r", encoding="utf-8") as f:
    raw_text_emb = json.load(f)
text_emb_map = SafeEmbDict(raw_text_emb, dim=PROJ_DIM)
print(f"[Success] Loaded {len(raw_text_emb)} 512-D text embeddings from {TEXT_EMB_FILE.name}.")

# ==========================================
# 3. DATA SPLIT SETUP
# ==========================================
print("[Info] Loading Stratified 80/20 Client Split...")
split_file = PROJECT_ROOT / "experiments" / "train_val_split.json"
with open(split_file, "r") as f:
    saved_split = json.load(f)
mapping = saved_split["train_mapping"]
val_cases_full = saved_split["val_cases_full"]
val_cases_fast = saved_split["val_cases_fast"]
case_to_client = saved_split["case_to_client"]

total_train = sum(len(v) for v in mapping.values())
print(f"[Success] Split maps {total_train} Train cases across {len(mapping)} clients.")
print(f"[Success] Held-out Unseen Validation Set: {len(val_cases_full)} cases.")

val_ds_fast = BraTSPreprocDataset(val_cases_fast, str(PREPROC_DIR), text_emb_map)
val_loader_fast = DataLoader(val_ds_fast, batch_size=1, shuffle=False, num_workers=0)
val_ds_full = BraTSPreprocDataset(val_cases_full, str(PREPROC_DIR), text_emb_map)
val_loader_full = DataLoader(val_ds_full, batch_size=1, shuffle=False, num_workers=0)

# ==========================================
# 4. INITIALIZE MODELS
# ==========================================
print("[Info] Initializing MONAI SegResNet (Main Branch) and VLM Adapter (Text Branch)...")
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
    if y.ndim == 4: y = y.unsqueeze(1)
    return y

# ==========================================
# 5. LOCAL CLIENT TRAINING
# ==========================================
def client_update(model, adapter_local, client_cases, local_epochs=2):
    model.train()
    adapter_local.train()
    optimizer = optim.AdamW(list(model.parameters()) + list(adapter_local.parameters()), lr=LR, weight_decay=1e-5)
    scaler = torch.amp.GradScaler("cuda", init_scale=8192.0)
    
    ds = BraTSPreprocDataset(client_cases, str(PREPROC_DIR), text_emb_map)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    for epoch in range(local_epochs):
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

    return ({k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            {k: v.detach().cpu().clone() for k, v in adapter_local.state_dict().items()},
            len(client_cases))

# ==========================================
# 6. EVALUATION FUNCTION
# ==========================================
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
                "Dice_Whole": round(d_w, 4), "Dice_Core": round(d_c, 4), "Dice_Enh": round(d_e, 4),
                "Dice_Mean": round(float(np.mean([d_w, d_c, d_e])), 4)
            }

            if compute_hd95:
                h_w = hausdorff95(pred, gt, class_id=1)
                h_c = hausdorff95(pred, gt, class_id=2)
                h_e = hausdorff95(pred, gt, class_id=4)
                hd95s["whole"].append(h_w)
                hd95s["core"].append(h_c)
                hd95s["enh"].append(h_e)
                record.update({"HD95_Whole": round(h_w, 2), "HD95_Core": round(h_c, 2), "HD95_Enh": round(h_e, 2)})

            per_case_records.append(record)

    summary = {k: (float(np.mean(v)), float(np.std(v))) for k, v in dices.items()}
    if compute_hd95:
        hd_summary = {f"hd95_{k}": (float(np.mean(v)), float(np.std(v))) for k, v in hd95s.items()}
        return summary, hd_summary, per_case_records
    return summary

# ==========================================
# 7. FEDERATED TRAINING LOOP WITH DP-SGD
# ==========================================
logs = []
client_ids = list(mapping.keys())
best_mean_dice = -1.0
SKIP_TRAINING = False

print("\n[Info] Starting DP-FedAvg Training Loop for 50 Rounds...")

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
        
        # 1. Standard FedAvg for SegResNet (Main Task)
        new_state = copy.deepcopy(local_states[0])
        for k in new_state.keys():
            if new_state[k].is_floating_point():
                new_state[k] = local_states[0][k] * (client_weights[0] / total_samples)
                for i in range(1, len(local_states)):
                    new_state[k] += local_states[i][k] * (client_weights[i] / total_samples)
        global_model.load_state_dict(new_state)

        # 2. Differential Privacy FedAvg (DP-FedAvg) for VLM Adapter
        global_adapter_w = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}
        aggregated_delta = {k: torch.zeros_like(v) for k, v in global_adapter_w.items() if v.is_floating_point()}
        
        for i, local_adapter_w in enumerate(local_adapters):
            weight = client_weights[i] / total_samples
            
            # Compute Delta (Update)
            delta = {k: (local_adapter_w[k] - global_adapter_w[k]) for k in global_adapter_w.keys() if global_adapter_w[k].is_floating_point()}
            
            # Compute L2 Norm of the Delta
            sq_sum = sum((v ** 2).sum().item() for v in delta.values())
            l2_norm = math.sqrt(sq_sum)
            
            # Clip the Delta
            clip_factor = max(1.0, l2_norm / DP_C)
            
            # Add Noise and Scale by Client Weight
            for k in delta.keys():
                clipped_v = delta[k] / clip_factor
                noise = torch.normal(mean=0.0, std=DP_SIGMA * DP_C, size=clipped_v.size(), device=clipped_v.device, dtype=clipped_v.dtype)
                noisy_v = clipped_v + noise
                aggregated_delta[k] += noisy_v * weight
                
        # Apply Aggregated Noisy Delta to Global Adapter
        new_adapter = copy.deepcopy(global_adapter_w)
        for k in aggregated_delta.keys():
            new_adapter[k] += aggregated_delta[k]
        adapter.load_state_dict(new_adapter)

        # Evaluate
        val_summary = evaluate_global(global_model, val_loader_fast, compute_hd95=False)
        current_mean_dice = float(np.mean([val_summary["whole"][0], val_summary["core"][0], val_summary["enh"][0]]))

        torch.save(global_model.state_dict(), MODELS_DIR / f"global_round_{rnd}.pth")
        if current_mean_dice > best_mean_dice:
            best_mean_dice = current_mean_dice
            torch.save(global_model.state_dict(), MODELS_DIR / "best_global_model.pth")
            torch.save(adapter.state_dict(), MODELS_DIR / "best_adapter.pth")

        elapsed = time.time() - start
        log = {"round": rnd, "selected": [str(c) for c in selected], "val": val_summary, 
               "mean_dice": round(current_mean_dice, 4), "best_mean_dice": round(best_mean_dice, 4), "time_s": round(elapsed, 2)}
        logs.append(log)
        print(f"[A5 DP-Adapter] Round {rnd:02d}/{ROUNDS} | Mean Dice: {current_mean_dice:.4f} (Best: {best_mean_dice:.4f}) | Time: {elapsed:.1f}s")

        with open(OUT_DIR / "train_logs_dp.json", "w") as f: json.dump(logs, f, indent=2)

# ==========================================
# 8. FINAL EVALUATION & ABLATION COMPARISON
# ==========================================
if not SKIP_TRAINING:
    print("\n[A5] Running Final Evaluation on all 246 unseen held-out cases...")
    global_model.load_state_dict(torch.load(MODELS_DIR / "best_global_model.pth", map_location=DEVICE))
    final_dice, final_hd95, per_case_list = evaluate_global(global_model, val_loader_full, compute_hd95=True, case_list=val_cases_full)

    for row in per_case_list:
        row["Partition_ID"] = str(case_to_client.get(row["Subject_ID"], "Unknown"))

    dp_case_df = pd.DataFrame(per_case_list)
    dp_case_df.to_csv(OUT_DIR / "final_per_case_metrics_dp.csv", index=False)
    
    dp_summary_df = pd.DataFrame([
        {"Region": reg.capitalize(), "Dice_Mean_SD": f"{final_dice[reg][0]:.4f} ± {final_dice[reg][1]:.4f}", 
         "HD95_Mean_SD": f"{final_hd95[f'hd95_{reg}'][0]:.2f} ± {final_hd95[f'hd95_{reg}'][1]:.2f}"}
        for reg in ["whole", "core", "enh"]
    ])
    dp_summary_df.to_csv(OUT_DIR / "final_paper_summary_dp.csv", index=False)
else:
    dp_case_df = pd.read_csv(OUT_DIR / "final_per_case_metrics_dp.csv")
    dp_case_df["Partition_ID"] = dp_case_df["Partition_ID"].astype(str)
    dp_case_df["Subject_ID"] = dp_case_df["Subject_ID"].astype(str)

print("\n[A5] Generating Standard vs. DP-SGD Adapter Comparison Tables & Plots...")
baseline_cases_path = BASELINE_RUN_DIR / "final_per_case_metrics.csv"

if baseline_cases_path.exists():
    baseline_case_df = pd.read_csv(baseline_cases_path)
    baseline_case_df["Partition_ID"] = baseline_case_df["Partition_ID"].astype(str)
    baseline_case_df["Subject_ID"] = baseline_case_df["Subject_ID"].astype(str)

    merged = pd.merge(
        baseline_case_df, dp_case_df,
        on=["Subject_ID", "Partition_ID"], suffixes=("_Standard", "_DP")
    )
    merged["Dice_Mean_Diff (DP - Standard)"] = (merged["Dice_Mean_DP"] - merged["Dice_Mean_Standard"]).round(4)
    merged.to_csv(OUT_DIR / "A5_paired_per_case_comparison.csv", index=False)

    comparison_rows = []
    for label, d_col, h_col in [("Whole", "Dice_Whole", "HD95_Whole"), ("Core", "Dice_Core", "HD95_Core"), 
                                ("Enh", "Dice_Enh", "HD95_Enh"), ("Mean", "Dice_Mean", None)]:
        t_d, s_d = merged[f"{d_col}_Standard"], merged[f"{d_col}_DP"]
        p_val_str = f"{wilcoxon(t_d, s_d)[1]:.4f}" if HAS_SCIPY else "N/A"

        if h_col is not None:
            t_h, s_h = merged[f"{h_col}_Standard"], merged[f"{h_col}_DP"]
            t_hd_str, s_hd_str = f"{t_h.mean():.2f} ± {t_h.std():.2f}", f"{s_h.mean():.2f} ± {s_h.std():.2f}"
            diff_hd = f"{s_h.mean() - t_h.mean():+.2f}"
        else:
            t_h_mean = merged[["HD95_Whole_Standard", "HD95_Core_Standard", "HD95_Enh_Standard"]].mean(axis=1)
            s_h_mean = merged[["HD95_Whole_DP", "HD95_Core_DP", "HD95_Enh_DP"]].mean(axis=1)
            t_hd_str, s_hd_str = f"{t_h_mean.mean():.2f} ± {t_h_mean.std():.2f}", f"{s_h_mean.mean():.2f} ± {s_h_mean.std():.2f}"
            diff_hd = f"{s_h_mean.mean() - t_h_mean.mean():+.2f}"

        comparison_rows.append({
            "Region": label,
            "Standard_Adapter_Dice": f"{t_d.mean():.4f} ± {t_d.std():.4f}",
            "DP_Adapter_Dice": f"{s_d.mean():.4f} ± {s_d.std():.4f}",
            "Dice_Delta (DP - Standard)": f"{s_d.mean() - t_d.mean():+.4f}",
            "Wilcoxon_p_value": p_val_str,
            "Standard_HD95": t_hd_str,
            "DP_HD95": s_hd_str,
            "HD95_Delta (DP - Standard)": diff_hd,
        })

    a5_summary_df = pd.DataFrame(comparison_rows)
    a5_summary_df.to_csv(OUT_DIR / "A5_comparison_summary.csv", index=False)
    print("\n=== ABLATION A5 SUMMARY (STANDARD VS. DP-SGD ADAPTER) ===")
    print(a5_summary_df.to_string(index=False))

    # Plot Grouped Bar Chart
    labels = ["Whole Tumor", "Tumor Core", "Enhancing", "Mean Dice"]
    t_means = [merged["Dice_Whole_Standard"].mean(), merged["Dice_Core_Standard"].mean(),
               merged["Dice_Enh_Standard"].mean(), merged["Dice_Mean_Standard"].mean()]
    s_means = [merged["Dice_Whole_DP"].mean(), merged["Dice_Core_DP"].mean(),
               merged["Dice_Enh_DP"].mean(), merged["Dice_Mean_DP"].mean()]

    x_pos = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    b1 = ax.bar(x_pos - width/2, t_means, width, label="Standard Adapter", color="#2b5c8f", edgecolor="black")
    b2 = ax.bar(x_pos + width/2, s_means, width, label=f"DP Adapter (C={DP_C}, σ={DP_SIGMA})", color="#66a61e", edgecolor="black")

    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.annotate(f"{h:.4f}", xy=(bar.get_x() + bar.get_width()/2, h), xytext=(0, 3), 
                    textcoords="offset points", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Unseen Test Set Dice Score", fontweight="bold")
    ax.set_title("Ablation A5: Privacy-Utility Tradeoff (DP on VLM Adapter)", fontweight="bold")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "A5_dice_comparison_barplot.png", dpi=300)
    plt.close()

    # Convergence Plot
    trainable_logs_path = BASELINE_RUN_DIR / "train_logs.json"
    if trainable_logs_path.exists():
        with open(trainable_logs_path, "r") as f: t_logs = json.load(f)
        with open(OUT_DIR / "train_logs_dp.json", "r") as f: s_logs = json.load(f)
        rounds_x = [e["round"] + 1 for e in s_logs]
        plt.figure(figsize=(9, 5), dpi=300)
        plt.plot(rounds_x, [e["mean_dice"] for e in t_logs], label="Standard Adapter", color="#2b5c8f", linewidth=2.2)
        plt.plot(rounds_x, [e["mean_dice"] for e in s_logs], label=f"DP Adapter", color="#66a61e", linestyle="--", linewidth=2.2)
        plt.title("Ablation A5: Federated Convergence (Standard vs. DP-SGD)", fontweight="bold")
        plt.xlabel("Communication Round", fontweight="bold")
        plt.ylabel("Validation Mean Dice", fontweight="bold")
        plt.grid(True, linestyle=":", alpha=0.6)
        plt.legend(loc="lower right")
        plt.tight_layout()
        plt.savefig(FIG_DIR / "A5_convergence_comparison.png", dpi=300)
        plt.close()

print(f"\n[Done] All Ablation A5 outputs saved to: {OUT_DIR}")