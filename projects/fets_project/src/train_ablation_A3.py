# src/train_ablation_A3.py
"""
Ablation A3: VLM Adapter Frozen vs. Trainable (at optimal VLM_LAMBDA = 0.1, LOCAL_EPOCHS = 2)
- Runs the Frozen Adapter federated training (50 rounds, SEED=42).
- Automatically loads the completed Trainable Adapter baseline from experiments/run_lambda_0.1_ep_2.
- Saves all Frozen outputs + side-by-side Trainable vs. Frozen comparison CSVs and 300 DPI plots into experiments/A3/.
"""

import os
import sys
import time
import copy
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

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from monai.networks.nets import SegResNet
from monai.losses import DiceCELoss

from src.dataset import BraTSPreprocDataset
from src.vlm_adapter import VLMAdapter
from src.eval_metrics import dice_score, hausdorff95

# ==========================================
# 1. CONFIGURATION & HYPERPARAMETERS (MATCHES OPTIMAL A2 RUN)
# ==========================================
ROUNDS = 50
CLIENTS_PER_ROUND = 6
LOCAL_EPOCHS = 2
LR = 1e-4
BATCH_SIZE = 1
VLM_LAMBDA = 0.1          # Optimal lambda from A2 sweep
PROJ_DIM = 512
ADAPTER_TRAINABLE = False # A3 Ablation: Freeze VLMAdapter

SRC_DIR = Path(__file__).resolve().parent
PREPROC_DIR = PROJECT_ROOT / "data_preproc"
CLIENTS_CSV = (SRC_DIR / "clients.csv") if (SRC_DIR / "clients.csv").exists() else (PROJECT_ROOT / "clients.csv")

# Locate text_embeddings.json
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
    raise FileNotFoundError(f"Could not find a non-empty text_embeddings.json in {SRC_DIR} or {PROJECT_ROOT}")

# All A3 outputs go into experiments/A3/
OUT_DIR = PROJECT_ROOT / "experiments" / "A3"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR = OUT_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)

# Reference path to the already-completed Trainable Adapter run
TRAINABLE_RUN_DIR = PROJECT_ROOT / "experiments" / f"run_lambda_{VLM_LAMBDA}_ep_{LOCAL_EPOCHS}"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42
torch.manual_seed(SEED)
random.seed(SEED)
np.random.seed(SEED)

split_file = PROJECT_ROOT / "experiments" / "train_val_split.json"

# ==========================================
# 2. SAFE TEXT EMBEDDING LOADER
# ==========================================
class SafeEmbDict(dict):
    """Returns a 512-d zero vector if a subject ID is missing from text_embeddings.json."""
    def __init__(self, initial_data=None, dim=512):
        super().__init__()
        self.default_vec = [0.0] * dim
        if isinstance(initial_data, dict):
            for k, v in initial_data.items():
                vec = v.get("embedding", v.get("text_emb", v)) if isinstance(v, dict) else v
                self[str(k).strip()] = vec
                clean_k = Path(str(k).strip()).stem.replace(".nii", "")
                self[clean_k] = vec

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
print(f"[Info] Loaded {len(raw_text_emb)} text embeddings from {TEXT_EMB_FILE}.")

# ==========================================
# 3. LOAD SHARED 80/20 SPLIT
# ==========================================
df = pd.read_csv(CLIENTS_CSV)
raw_mapping = df.groupby("Partition_ID")["Subject_ID"].apply(list).to_dict()
available_set = {p.stem for p in Path(PREPROC_DIR).glob("*.npz")}

if split_file.exists():
    with open(split_file, "r") as f:
        saved_split = json.load(f)
    mapping = saved_split["train_mapping"]
    val_cases_full = saved_split["val_cases_full"]
    val_cases_fast = saved_split["val_cases_fast"]
    case_to_client = saved_split["case_to_client"]
    print(f"[Info] Loaded existing 80/20 split from {split_file}")
else:
    raise FileNotFoundError(f"Expected shared split file at {split_file} so A3 matches A2.")

val_ds_fast = BraTSPreprocDataset(val_cases_fast, str(PREPROC_DIR), text_emb_map)
val_loader_fast = DataLoader(val_ds_fast, batch_size=1, shuffle=False, num_workers=0)

val_ds_full = BraTSPreprocDataset(val_cases_full, str(PREPROC_DIR), text_emb_map)
val_loader_full = DataLoader(val_ds_full, batch_size=1, shuffle=False, num_workers=0)

# ==========================================
# 4. INITIALIZE SegResNet & FROZEN VLM ADAPTER
# ==========================================
global_model = SegResNet(
    spatial_dims=3,
    init_filters=16,
    in_channels=4,
    out_channels=4,
    dropout_prob=0.2,
    blocks_down=(1, 2, 2, 4),
    blocks_up=(1, 1, 1),
).to(DEVICE)

bottleneck_channels = 128
adapter = VLMAdapter(in_channels=bottleneck_channels, proj_dim=PROJ_DIM).to(DEVICE)

# Freeze adapter parameters for Ablation A3
for param in adapter.parameters():
    param.requires_grad = ADAPTER_TRAINABLE
adapter.eval()

segresnet_params = sum(p.numel() for p in global_model.parameters() if p.requires_grad)
adapter_total_params = sum(p.numel() for p in adapter.parameters())
adapter_trainable_params = sum(p.numel() for p in adapter.parameters() if p.requires_grad)
print(f"[Ablation A3] SegResNet Trainable Params: {segresnet_params:,} | "
      f"VLMAdapter Trainable Params: {adapter_trainable_params:,} / {adapter_total_params:,} (Frozen)")

criterion_seg = DiceCELoss(to_onehot_y=True, softmax=True, squared_pred=True)

def forward_segresnet_with_bottleneck(model, x):
    bottleneck, down_x = model.encode(x)
    down_x.reverse()
    logits = model.decode(bottleneck, down_x)
    return logits, bottleneck

def format_target_mask(y):
    y = y.long()
    y[y == 4] = 3
    y = torch.clamp(y, min=0, max=3)
    if y.ndim == 4:
        y = y.unsqueeze(1)
    return y

# ==========================================
# 5. LOCAL CLIENT TRAINING (ADAPTER FROZEN)
# ==========================================
def client_update_frozen_adapter(model, adapter_frozen, client_cases, local_epochs=2):
    model.train()
    adapter_frozen.eval()  # Keep frozen adapter in eval mode

    # Only optimize SegResNet parameters!
    optimizer = optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=1e-5
    )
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
                    # Gradients flow through frozen adapter into SegResNet bottleneck
                    img_vec = adapter_frozen(bottleneck).float()
                    img_vec = nn.functional.normalize(img_vec, dim=1)

                    text_vec = batch["text_emb"].to(DEVICE).float()
                    text_vec = nn.functional.normalize(text_vec, dim=1)

                    vlm_loss = 1.0 - (img_vec * text_vec).sum(dim=1).mean()

                loss = seg_loss + VLM_LAMBDA * vlm_loss

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

    del optimizer, scaler, loss, seg_loss, logits, bottleneck
    torch.cuda.empty_cache()

    model_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return model_weights, len(client_cases)

# ==========================================
# 6. EVALUATION FUNCTION
# ==========================================
@torch.no_grad()
def evaluate_global(model, loader, compute_hd95=False, case_list=None):
    model.eval()
    dices = {"whole": [], "core": [], "enh": []}
    hd95s = {"whole": [], "core": [], "enh": []}
    per_case_records = []

    for idx, batch in enumerate(loader):
        x = batch["image"].to(DEVICE).float()
        y = batch["seg"].to(DEVICE).long()
        logits = model(x)
        pred = logits.argmax(dim=1).cpu().numpy()[0]
        gt = y.cpu().numpy()[0]

        pred[pred == 3] = 4

        d_w = dice_score(pred, gt, class_id=1)
        d_c = dice_score(pred, gt, class_id=2)
        d_e = dice_score(pred, gt, class_id=4)

        dices["whole"].append(d_w)
        dices["core"].append(d_c)
        dices["enh"].append(d_e)

        record = {
            "Subject_ID": case_list[idx] if case_list and idx < len(case_list) else f"case_{idx}",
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

    summary = {
        k: (float(np.mean(v)) if v else 0.0, float(np.std(v)) if v else 0.0)
        for k, v in dices.items()
    }
    if compute_hd95:
        hd_summary = {
            f"hd95_{k}": (float(np.mean(v)) if v else 0.0, float(np.std(v)) if v else 0.0)
            for k, v in hd95s.items()
        }
        return summary, hd_summary, per_case_records
    return summary

# ==========================================
# 7. FEDERATED TRAINING LOOP (FedAvg - SegResNet Only)
# ==========================================
SKIP_TRAINING = True  # Toggle this to False if you ever need to retrain

if not SKIP_TRAINING:
    logs = []
    client_ids = list(mapping.keys())
    best_mean_dice = -1.0

    torch.save(adapter.state_dict(), MODELS_DIR / "frozen_initial_adapter.pth")

    for rnd in range(ROUNDS):
        selected = random.sample(client_ids, min(CLIENTS_PER_ROUND, len(client_ids)))
        local_states = []
        client_weights = []
        start = time.time()

        for cid in selected:
            cases = mapping[cid]
            local_model = copy.deepcopy(global_model)

            w_model, n_samples = client_update_frozen_adapter(
                local_model, adapter, cases, local_epochs=LOCAL_EPOCHS
            )
            local_states.append(w_model)
            client_weights.append(n_samples)

        # Sample-weighted FedAvg for SegResNet ONLY
        total_samples = sum(client_weights)
        new_state = copy.deepcopy(local_states[0])
        for k in new_state.keys():
            if new_state[k].is_floating_point():
                new_state[k] = local_states[0][k] * (client_weights[0] / total_samples)
                for i in range(1, len(local_states)):
                    new_state[k] += local_states[i][k] * (client_weights[i] / total_samples)
        global_model.load_state_dict(new_state)

        val_summary = evaluate_global(global_model, val_loader_fast, compute_hd95=False)
        current_mean_dice = float(np.mean([val_summary["whole"][0], val_summary["core"][0], val_summary["enh"][0]]))

        torch.save(global_model.state_dict(), MODELS_DIR / f"global_round_{rnd}.pth")
        if current_mean_dice > best_mean_dice:
            best_mean_dice = current_mean_dice
            torch.save(global_model.state_dict(), MODELS_DIR / "best_global_model.pth")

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
        print(f"[A3 Frozen] Round {rnd:02d}/{ROUNDS} | Mean Dice: {current_mean_dice:.4f} "
              f"(Best: {best_mean_dice:.4f}) | Val: {val_summary} | Time: {elapsed:.1f}s")

        with open(OUT_DIR / "train_logs_frozen.json", "w") as f:
            json.dump(logs, f, indent=2)
else:
    print("\n[A3] SKIP_TRAINING is True. Skipping 50-round training loop...")

# ==========================================
# 8. FINAL FULL EVALUATION (FROZEN ADAPTER)
# ==========================================
if not SKIP_TRAINING:
    print("\n[A3] Running Final Full Evaluation on all unseen held-out cases (Frozen Adapter)...")
    global_model.load_state_dict(torch.load(MODELS_DIR / "best_global_model.pth", map_location=DEVICE))

    final_dice, final_hd95, per_case_list = evaluate_global(
        global_model, val_loader_full, compute_hd95=True, case_list=val_cases_full
    )

    for row in per_case_list:
        row["Partition_ID"] = case_to_client.get(row["Subject_ID"], "Unknown")

    frozen_case_df = pd.DataFrame(per_case_list)
    frozen_case_df.to_csv(OUT_DIR / "final_per_case_metrics_frozen.csv", index=False)

    frozen_summary_df = pd.DataFrame([
        {
            "Region": reg.capitalize(),
            "Dice_Mean_SD": f"{final_dice[reg][0]:.4f} ± {final_dice[reg][1]:.4f}",
            "HD95_Mean_SD": f"{final_hd95[f'hd95_{reg}'][0]:.2f} ± {final_hd95[f'hd95_{reg}'][1]:.2f}",
        }
        for reg in ["whole", "core", "enh"]
    ])
    frozen_summary_df.to_csv(OUT_DIR / "final_paper_summary_frozen.csv", index=False)
else:
    print("[A3] Skipping evaluation. Loading already-saved frozen metrics...")
    frozen_case_df = pd.read_csv(OUT_DIR / "final_per_case_metrics_frozen.csv")

# ==========================================
# 9. DIRECT COMPARISON WITH TRAINABLE ADAPTER
# ==========================================
print("\n[A3] Generating Trainable vs. Frozen Adapter Comparison Tables & Plots...")
trainable_cases_path = TRAINABLE_RUN_DIR / "final_per_case_metrics.csv"
trainable_logs_path = TRAINABLE_RUN_DIR / "train_logs.json"
frozen_logs_path = OUT_DIR / "train_logs_frozen.json"

if trainable_cases_path.exists() and frozen_logs_path.exists():
    trainable_case_df = pd.read_csv(trainable_cases_path)

    # --- BUG FIX: Force Partition_ID and Subject_ID to string types in both DataFrames before merging ---
    trainable_case_df["Partition_ID"] = trainable_case_df["Partition_ID"].astype(str)
    frozen_case_df["Partition_ID"] = frozen_case_df["Partition_ID"].astype(str)
    trainable_case_df["Subject_ID"] = trainable_case_df["Subject_ID"].astype(str)
    frozen_case_df["Subject_ID"] = frozen_case_df["Subject_ID"].astype(str)

    merged = pd.merge(
        trainable_case_df,
        frozen_case_df,
        on=["Subject_ID", "Partition_ID"],
        suffixes=("_Trainable", "_Frozen")
    )
    merged["Dice_Mean_Diff (Trainable - Frozen)"] = (
        merged["Dice_Mean_Trainable"] - merged["Dice_Mean_Frozen"]
    ).round(4)
    merged.to_csv(OUT_DIR / "A3_paired_per_case_comparison.csv", index=False)

    comparison_rows = []
    regions = [("Whole", "Dice_Whole", "HD95_Whole"),
               ("Core", "Dice_Core", "HD95_Core"),
               ("Enh", "Dice_Enh", "HD95_Enh"),
               ("Mean", "Dice_Mean", None)]

    for label, d_col, h_col in regions:
        t_d = merged[f"{d_col}_Trainable"]
        f_d = merged[f"{d_col}_Frozen"]

        p_val_str = "N/A"
        if HAS_SCIPY:
            try:
                _, p_val = wilcoxon(t_d, f_d)
                p_val_str = f"{p_val:.4f}"
            except Exception:
                p_val_str = "1.0000"

        if h_col is not None:
            t_h = merged[f"{h_col}_Trainable"]
            f_h = merged[f"{h_col}_Frozen"]
            t_hd_str = f"{t_h.mean():.2f} ± {t_h.std():.2f}"
            f_hd_str = f"{f_h.mean():.2f} ± {f_h.std():.2f}"
            diff_hd = f"{t_h.mean() - f_h.mean():+.2f}"
        else:
            t_h_mean = merged[["HD95_Whole_Trainable", "HD95_Core_Trainable", "HD95_Enh_Trainable"]].mean(axis=1)
            f_h_mean = merged[["HD95_Whole_Frozen", "HD95_Core_Frozen", "HD95_Enh_Frozen"]].mean(axis=1)
            t_hd_str = f"{t_h_mean.mean():.2f} ± {t_h_mean.std():.2f}"
            f_hd_str = f"{f_h_mean.mean():.2f} ± {f_h_mean.std():.2f}"
            diff_hd = f"{t_h_mean.mean() - f_h_mean.mean():+.2f}"

        comparison_rows.append({
            "Region": label,
            "Trainable_Adapter_Dice": f"{t_d.mean():.4f} ± {t_d.std():.4f}",
            "Frozen_Adapter_Dice": f"{f_d.mean():.4f} ± {f_d.std():.4f}",
            "Dice_Delta (Trainable - Frozen)": f"{t_d.mean() - f_d.mean():+.4f}",
            "Wilcoxon_p_value": p_val_str,
            "Trainable_Adapter_HD95": t_hd_str,
            "Frozen_Adapter_HD95": f_hd_str,
            "HD95_Delta (Trainable - Frozen)": diff_hd,
            "Adapter_Params_Transmitted": f"{adapter_total_params:,} vs. 0",
        })

    a3_summary_df = pd.DataFrame(comparison_rows)
    a3_summary_df.to_csv(OUT_DIR / "A3_comparison_summary.csv", index=False)

    client_comp = merged.groupby("Partition_ID").agg(
        Test_Cases=("Subject_ID", "count"),
        Trainable_Mean_Dice=("Dice_Mean_Trainable", lambda x: round(x.mean(), 4)),
        Frozen_Mean_Dice=("Dice_Mean_Frozen", lambda x: round(x.mean(), 4)),
        Delta_Dice=("Dice_Mean_Diff (Trainable - Frozen)", lambda x: round(x.mean(), 4))
    ).reset_index()
    
    # Sort naturally by Partition ID
    if client_comp["Partition_ID"].str.isdigit().all():
        client_comp["sort_key"] = client_comp["Partition_ID"].astype(int)
        client_comp = client_comp.sort_values("sort_key").drop(columns="sort_key")
        
    client_comp.to_csv(OUT_DIR / "A3_per_client_comparison.csv", index=False)

    print("\n=== ABLATION A3 SUMMARY (TRAINABLE VS. FROZEN ADAPTER) ===")
    print(a3_summary_df.to_string(index=False))

    # --- Plot 1: Convergence Curve (Trainable vs. Frozen) ---
    with open(trainable_logs_path, "r") as f:
        trainable_logs = json.load(f)
    with open(frozen_logs_path, "r") as f:
        frozen_logs = json.load(f)

    rounds_x = [e["round"] + 1 for e in frozen_logs]
    plt.figure(figsize=(9, 5), dpi=300)
    plt.plot(rounds_x, [e["mean_dice"] for e in trainable_logs],
             label="Trainable Adapter (λ=0.1)", color="#1b9e77", linewidth=2.2)
    plt.plot(rounds_x, [e["mean_dice"] for e in frozen_logs],
             label="Frozen Adapter (λ=0.1)", color="#d95f02", linestyle="--", linewidth=2.2)
    plt.title("Ablation A3: Federated Convergence (Trainable vs. Frozen Adapter)", fontweight="bold")
    plt.xlabel("Communication Round", fontweight="bold")
    plt.ylabel("Validation Mean Dice", fontweight="bold")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "A3_convergence_comparison.png", dpi=300)
    plt.close()

    # --- Plot 2: Grouped Bar Chart (WT, TC, ET, Mean Dice) ---
    labels = ["Whole Tumor", "Tumor Core", "Enhancing", "Mean Dice"]
    t_means = [merged["Dice_Whole_Trainable"].mean(), merged["Dice_Core_Trainable"].mean(),
               merged["Dice_Enh_Trainable"].mean(), merged["Dice_Mean_Trainable"].mean()]
    f_means = [merged["Dice_Whole_Frozen"].mean(), merged["Dice_Core_Frozen"].mean(),
               merged["Dice_Enh_Frozen"].mean(), merged["Dice_Mean_Frozen"].mean()]

    x_pos = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    b1 = ax.bar(x_pos - width/2, t_means, width, label="Trainable Adapter", color="#2b5c8f", edgecolor="black")
    b2 = ax.bar(x_pos + width/2, f_means, width, label="Frozen Adapter", color="#e6ab02", edgecolor="black")

    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.annotate(f"{h:.4f}", xy=(bar.get_x() + bar.get_width()/2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Unseen Test Set Dice Score", fontweight="bold")
    ax.set_title("Ablation A3: Trainable vs. Frozen VLM Adapter (N = 246)", fontweight="bold")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "A3_dice_comparison_barplot.png", dpi=300)
    plt.close()

    # --- Plot 3: Boxplot Comparison ---
    fig, ax = plt.subplots(figsize=(9, 5), dpi=300)
    box_data = [
        merged["Dice_Whole_Trainable"], merged["Dice_Whole_Frozen"],
        merged["Dice_Core_Trainable"], merged["Dice_Core_Frozen"],
        merged["Dice_Enh_Trainable"], merged["Dice_Enh_Frozen"],
        merged["Dice_Mean_Trainable"], merged["Dice_Mean_Frozen"],
    ]
    bp = ax.boxplot(box_data, patch_artist=True, showfliers=False)
    colors = ["#2b5c8f", "#e6ab02"] * 4
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.85)

    ax.set_xticks([1.5, 3.5, 5.5, 7.5])
    ax.set_xticklabels(["Whole Tumor", "Tumor Core", "Enhancing", "Mean Dice"], fontweight="bold")
    ax.set_ylabel("Dice Similarity Coefficient", fontweight="bold")
    ax.set_title("Ablation A3: Test Set Dice (Trainable [Blue] vs. Frozen [Gold])", fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "A3_boxplot_comparison.png", dpi=300)
    plt.close()

print(f"\n[Done] All Ablation A3 comparison outputs, CSVs, and figures saved to: {OUT_DIR}")








# ==========================================
# 7. FEDERATED TRAINING LOOP (FedAvg - SegResNet Only)
# ==========================================
# logs = []
# client_ids = list(mapping.keys())
# best_mean_dice = -1.0

# # Save the fixed initial adapter once for reproducibility
# torch.save(adapter.state_dict(), MODELS_DIR / "frozen_initial_adapter.pth")

# for rnd in range(ROUNDS):
#     selected = random.sample(client_ids, min(CLIENTS_PER_ROUND, len(client_ids)))
#     local_states = []
#     client_weights = []
#     start = time.time()

#     for cid in selected:
#         cases = mapping[cid]
#         local_model = copy.deepcopy(global_model)

#         w_model, n_samples = client_update_frozen_adapter(
#             local_model, adapter, cases, local_epochs=LOCAL_EPOCHS
#         )
#         local_states.append(w_model)
#         client_weights.append(n_samples)

#     # Sample-weighted FedAvg for SegResNet ONLY (Adapter is frozen & not transmitted)
#     total_samples = sum(client_weights)
#     new_state = copy.deepcopy(local_states[0])
#     for k in new_state.keys():
#         if new_state[k].is_floating_point():
#             new_state[k] = local_states[0][k] * (client_weights[0] / total_samples)
#             for i in range(1, len(local_states)):
#                 new_state[k] += local_states[i][k] * (client_weights[i] / total_samples)
#     global_model.load_state_dict(new_state)

#     # Fast Per-Round Evaluation
#     val_summary = evaluate_global(global_model, val_loader_fast, compute_hd95=False)
#     current_mean_dice = float(np.mean([val_summary["whole"][0], val_summary["core"][0], val_summary["enh"][0]]))

#     torch.save(global_model.state_dict(), MODELS_DIR / f"global_round_{rnd}.pth")
#     if current_mean_dice > best_mean_dice:
#         best_mean_dice = current_mean_dice
#         torch.save(global_model.state_dict(), MODELS_DIR / "best_global_model.pth")

#     elapsed = time.time() - start
#     log = {
#         "round": rnd,
#         "selected": [str(c) for c in selected],
#         "val": val_summary,
#         "mean_dice": round(current_mean_dice, 4),
#         "best_mean_dice": round(best_mean_dice, 4),
#         "time_s": round(elapsed, 2),
#     }
#     logs.append(log)
#     print(f"[A3 Frozen] Round {rnd:02d}/{ROUNDS} | Mean Dice: {current_mean_dice:.4f} "
#           f"(Best: {best_mean_dice:.4f}) | Val: {val_summary} | Time: {elapsed:.1f}s")

#     with open(OUT_DIR / "train_logs_frozen.json", "w") as f:
#         json.dump(logs, f, indent=2)

# # ==========================================
# # 8. FINAL FULL EVALUATION (FROZEN ADAPTER)
# # ==========================================
# print("\n[A3] Running Final Full Evaluation on all unseen held-out cases (Frozen Adapter)...")
# global_model.load_state_dict(torch.load(MODELS_DIR / "best_global_model.pth", map_location=DEVICE))

# final_dice, final_hd95, per_case_list = evaluate_global(
#     global_model, val_loader_full, compute_hd95=True, case_list=val_cases_full
# )

# for row in per_case_list:
#     row["Partition_ID"] = case_to_client.get(row["Subject_ID"], "Unknown")

# frozen_case_df = pd.DataFrame(per_case_list)
# frozen_case_df.to_csv(OUT_DIR / "final_per_case_metrics_frozen.csv", index=False)

# frozen_summary_df = pd.DataFrame([
#     {
#         "Region": reg.capitalize(),
#         "Dice_Mean_SD": f"{final_dice[reg][0]:.4f} ± {final_dice[reg][1]:.4f}",
#         "HD95_Mean_SD": f"{final_hd95[f'hd95_{reg}'][0]:.2f} ± {final_hd95[f'hd95_{reg}'][1]:.2f}",
#     }
#     for reg in ["whole", "core", "enh"]
# ])
# frozen_summary_df.to_csv(OUT_DIR / "final_paper_summary_frozen.csv", index=False)

# # ==========================================
# # 9. DIRECT COMPARISON WITH TRAINABLE ADAPTER (run_lambda_0.1_ep_2)
# # ==========================================
# print("\n[A3] Generating Trainable vs. Frozen Adapter Comparison Tables & Plots...")
# trainable_cases_path = TRAINABLE_RUN_DIR / "final_per_case_metrics.csv"
# trainable_logs_path = TRAINABLE_RUN_DIR / "train_logs.json"

# if trainable_cases_path.exists():
#     trainable_case_df = pd.read_csv(trainable_cases_path)

#     # Merge on Subject_ID for exact paired statistical comparison
#     merged = pd.merge(
#         trainable_case_df,
#         frozen_case_df,
#         on=["Subject_ID", "Partition_ID"],
#         suffixes=("_Trainable", "_Frozen")
#     )
#     merged["Dice_Mean_Diff (Trainable - Frozen)"] = (
#         merged["Dice_Mean_Trainable"] - merged["Dice_Mean_Frozen"]
#     ).round(4)
#     merged.to_csv(OUT_DIR / "A3_paired_per_case_comparison.csv", index=False)

#     # Build Master A3 Comparison Table (Dice, HD95, Params, Comm Cost, Wilcoxon p-value)
#     comparison_rows = []
#     regions = [("Whole", "Dice_Whole", "HD95_Whole"),
#                ("Core", "Dice_Core", "HD95_Core"),
#                ("Enh", "Dice_Enh", "HD95_Enh"),
#                ("Mean", "Dice_Mean", None)]

#     for label, d_col, h_col in regions:
#         t_d = merged[f"{d_col}_Trainable"]
#         f_d = merged[f"{d_col}_Frozen"]

#         p_val_str = "N/A"
#         if HAS_SCIPY:
#             try:
#                 _, p_val = wilcoxon(t_d, f_d)
#                 p_val_str = f"{p_val:.4f}"
#             except Exception:
#                 p_val_str = "1.0000"

#         if h_col is not None:
#             t_h = merged[f"{h_col}_Trainable"]
#             f_h = merged[f"{h_col}_Frozen"]
#             t_hd_str = f"{t_h.mean():.2f} ± {t_h.std():.2f}"
#             f_hd_str = f"{f_h.mean():.2f} ± {f_h.std():.2f}"
#             diff_hd = f"{t_h.mean() - f_h.mean():+.2f}"
#         else:
#             t_h_mean = merged[["HD95_Whole_Trainable", "HD95_Core_Trainable", "HD95_Enh_Trainable"]].mean(axis=1)
#             f_h_mean = merged[["HD95_Whole_Frozen", "HD95_Core_Frozen", "HD95_Enh_Frozen"]].mean(axis=1)
#             t_hd_str = f"{t_h_mean.mean():.2f} ± {t_h_mean.std():.2f}"
#             f_hd_str = f"{f_h_mean.mean():.2f} ± {f_h_mean.std():.2f}"
#             diff_hd = f"{t_h_mean.mean() - f_h_mean.mean():+.2f}"

#         comparison_rows.append({
#             "Region": label,
#             "Trainable_Adapter_Dice": f"{t_d.mean():.4f} ± {t_d.std():.4f}",
#             "Frozen_Adapter_Dice": f"{f_d.mean():.4f} ± {f_d.std():.4f}",
#             "Dice_Delta (Trainable - Frozen)": f"{t_d.mean() - f_d.mean():+.4f}",
#             "Wilcoxon_p_value": p_val_str,
#             "Trainable_Adapter_HD95": t_hd_str,
#             "Frozen_Adapter_HD95": f_hd_str,
#             "HD95_Delta (Trainable - Frozen)": diff_hd,
#             "Adapter_Params_Transmitted": f"{adapter_total_params:,} vs. 0",
#         })

#     a3_summary_df = pd.DataFrame(comparison_rows)
#     a3_summary_df.to_csv(OUT_DIR / "A3_comparison_summary.csv", index=False)

#     # Per-Client Fairness Comparison Table
#     client_comp = merged.groupby("Partition_ID").agg(
#         Test_Cases=("Subject_ID", "count"),
#         Trainable_Mean_Dice=("Dice_Mean_Trainable", lambda x: round(x.mean(), 4)),
#         Frozen_Mean_Dice=("Dice_Mean_Frozen", lambda x: round(x.mean(), 4)),
#         Delta_Dice=("Dice_Mean_Diff (Trainable - Frozen)", lambda x: round(x.mean(), 4))
#     ).reset_index()
#     client_comp.to_csv(OUT_DIR / "A3_per_client_comparison.csv", index=False)

#     print("\n=== ABLATION A3 SUMMARY (TRAINABLE VS. FROZEN ADAPTER) ===")
#     print(a3_summary_df.to_string(index=False))

#     # --- Plot 1: Convergence Curve (Trainable vs. Frozen) ---
#     if trainable_logs_path.exists():
#         with open(trainable_logs_path, "r") as f:
#             trainable_logs = json.load(f)

#         rounds_x = [e["round"] + 1 for e in logs]
#         plt.figure(figsize=(9, 5), dpi=300)
#         plt.plot(rounds_x, [e["mean_dice"] for e in trainable_logs],
#                  label="Trainable Adapter (λ=0.1)", color="#1b9e77", linewidth=2.2)
#         plt.plot(rounds_x, [e["mean_dice"] for e in logs],
#                  label="Frozen Adapter (λ=0.1)", color="#d95f02", linestyle="--", linewidth=2.2)
#         plt.title("Ablation A3: Federated Convergence (Trainable vs. Frozen Adapter)", fontweight="bold")
#         plt.xlabel("Communication Round", fontweight="bold")
#         plt.ylabel("Validation Mean Dice", fontweight="bold")
#         plt.grid(True, linestyle=":", alpha=0.6)
#         plt.legend(loc="lower right")
#         plt.tight_layout()
#         plt.savefig(FIG_DIR / "A3_convergence_comparison.png", dpi=300)
#         plt.close()

#     # --- Plot 2: Grouped Bar Chart (WT, TC, ET, Mean Dice) ---
#     labels = ["Whole Tumor", "Tumor Core", "Enhancing", "Mean Dice"]
#     t_means = [merged["Dice_Whole_Trainable"].mean(), merged["Dice_Core_Trainable"].mean(),
#                merged["Dice_Enh_Trainable"].mean(), merged["Dice_Mean_Trainable"].mean()]
#     f_means = [merged["Dice_Whole_Frozen"].mean(), merged["Dice_Core_Frozen"].mean(),
#                merged["Dice_Enh_Frozen"].mean(), merged["Dice_Mean_Frozen"].mean()]

#     x_pos = np.arange(len(labels))
#     width = 0.35
#     fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
#     b1 = ax.bar(x_pos - width/2, t_means, width, label="Trainable Adapter", color="#2b5c8f", edgecolor="black")
#     b2 = ax.bar(x_pos + width/2, f_means, width, label="Frozen Adapter", color="#e6ab02", edgecolor="black")

#     for bar in list(b1) + list(b2):
#         h = bar.get_height()
#         ax.annotate(f"{h:.4f}", xy=(bar.get_x() + bar.get_width()/2, h),
#                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

#     ax.set_ylim(0, 1.0)
#     ax.set_ylabel("Unseen Test Set Dice Score", fontweight="bold")
#     ax.set_title("Ablation A3: Trainable vs. Frozen VLM Adapter (N = 246)", fontweight="bold")
#     ax.set_xticks(x_pos)
#     ax.set_xticklabels(labels, fontweight="bold")
#     ax.legend(loc="lower right")
#     ax.grid(axis="y", linestyle=":", alpha=0.6)
#     plt.tight_layout()
#     plt.savefig(FIG_DIR / "A3_dice_comparison_barplot.png", dpi=300)
#     plt.close()

#     # --- Plot 3: Boxplot Comparison ---
#     fig, ax = plt.subplots(figsize=(9, 5), dpi=300)
#     box_data = [
#         merged["Dice_Whole_Trainable"], merged["Dice_Whole_Frozen"],
#         merged["Dice_Core_Trainable"], merged["Dice_Core_Frozen"],
#         merged["Dice_Enh_Trainable"], merged["Dice_Enh_Frozen"],
#         merged["Dice_Mean_Trainable"], merged["Dice_Mean_Frozen"],
#     ]
#     bp = ax.boxplot(box_data, patch_artist=True, showfliers=False)
#     colors = ["#2b5c8f", "#e6ab02"] * 4
#     for patch, color in zip(bp["boxes"], colors):
#         patch.set_facecolor(color)
#         patch.set_alpha(0.85)

#     ax.set_xticks([1.5, 3.5, 5.5, 7.5])
#     ax.set_xticklabels(["Whole Tumor", "Tumor Core", "Enhancing", "Mean Dice"], fontweight="bold")
#     ax.set_ylabel("Dice Similarity Coefficient", fontweight="bold")
#     ax.set_title("Ablation A3: Test Set Dice Distribution (Trainable [Blue] vs. Frozen [Gold])", fontweight="bold")
#     ax.grid(axis="y", linestyle=":", alpha=0.6)
#     plt.tight_layout()
#     plt.savefig(FIG_DIR / "A3_boxplot_comparison.png", dpi=300)
#     plt.close()

# print(f"\n[Done] All Ablation A3 outputs, models, CSVs, and figures saved to: {OUT_DIR}")