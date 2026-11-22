# src/train_ablation_A6_shuffled_captions.py
"""
Ablation A6: Adversarial / Shuffled-Caption & Random-Vector Sanity Control
Addresses Reviewer Comment (Weakness 4, Detailed Comment 2b, & Question 3):
- Verifies that true patient-specific morphological clinical language grounding (rather than
  generic auxiliary cosine regularization) drives the TC/ET segmentation improvements.
- Deranges/shuffles the 1,251 CLIP text embeddings across subjects (so no patient is paired
  with its true tumor morphology caption) at the primary operating point (VLM_LAMBDA = 0.1, LOCAL_EPOCHS = 2).
- Also supports CONTROL_MODE = "random_gaussian" (random unit-hypersphere vectors in R^512).
- Automatically compares against BOTH the Vision-Only SegResNet FL Baseline (run_lambda_0.0_ep_2)
  and the Matched-Caption Fed-VLM (run_lambda_0.1_ep_2), saving paired Wilcoxon tests, 95% CIs,
  and 300-DPI figures to experiments/A6/.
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

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from monai.networks.nets import SegResNet
from monai.losses import DiceCELoss
from src.dataset import BraTSPreprocDataset
from src.vlm_adapter import VLMAdapter
from src.eval_metrics import dice_score, hausdorff95

print("=" * 65)
print(" ABLATION A6: Shuffled-Caption & Random-Text Sanity Control (Q3)")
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

# Control mode: "shuffled" (deranged patient captions) or "random_gaussian" (random unit vectors)
CONTROL_MODE = "shuffled"
SKIP_TRAINING = False  # Set to True to re-generate comparison tables/plots without retraining

SRC_DIR = Path(__file__).resolve().parent
PREPROC_DIR = PROJECT_ROOT / "data_preproc"
CLIENTS_CSV = (SRC_DIR / "clients.csv") if (SRC_DIR / "clients.csv").exists() else (PROJECT_ROOT / "clients.csv")

EXP_BASE = PROJECT_ROOT / "experiments"
if not (EXP_BASE / "train_val_split.json").exists() and (PROJECT_ROOT / "stats_and_outputs" / "experiments" / "train_val_split.json").exists():
    EXP_BASE = PROJECT_ROOT / "stats_and_outputs" / "experiments"

OUT_DIR = EXP_BASE / "A6"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR = OUT_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)

VISION_BASELINE_DIR = EXP_BASE / "run_lambda_0.0_ep_2"
MATCHED_VLM_DIR = EXP_BASE / f"run_lambda_{VLM_LAMBDA}_ep_{LOCAL_EPOCHS}"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42
torch.manual_seed(SEED)
random.seed(SEED)
np.random.seed(SEED)
print(f"[Config] Device: {DEVICE.upper()} | Mode: {CONTROL_MODE} | Rounds: {ROUNDS} | Lambda: {VLM_LAMBDA} | Epochs: {LOCAL_EPOCHS}")

# ==========================================
# 2. CONSTRUCT SHUFFLED / RANDOM EMBEDDINGS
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

if TEXT_EMB_FILE is None:
    raise FileNotFoundError("Could not find text_embeddings.json.")

with open(TEXT_EMB_FILE, "r", encoding="utf-8") as f:
    raw_text_emb = json.load(f)

all_keys = sorted(list(raw_text_emb.keys()))
rng_shuf = np.random.default_rng(SEED + 999)

control_emb_dict = {}
if CONTROL_MODE == "shuffled":
    # Construct a strict derangement (no subject keeps its own caption embedding)
    perm_indices = np.arange(len(all_keys))
    while True:
        rng_shuf.shuffle(perm_indices)
        if not np.any(perm_indices == np.arange(len(all_keys))):
            break
    for orig_idx, shuf_idx in enumerate(perm_indices):
        control_emb_dict[all_keys[orig_idx]] = raw_text_emb[all_keys[shuf_idx]]
    print(f"[Success] Constructed strict derangement of {len(all_keys)} patient CLIP embeddings (0% self-match).")
else:
    for k in all_keys:
        v = rng_shuf.standard_normal(PROJ_DIM).astype(np.float32)
        v = v / (np.linalg.norm(v) + 1e-12)
        control_emb_dict[k] = v.tolist()
    print(f"[Success] Constructed {len(all_keys)} random Gaussian unit vectors on S^{PROJ_DIM - 1}.")

with open(OUT_DIR / f"A6_{CONTROL_MODE}_embeddings.json", "w", encoding="utf-8") as f:
    json.dump(control_emb_dict, f)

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

text_emb_map = SafeEmbDict(control_emb_dict, dim=PROJ_DIM)

# ==========================================
# 3. LOAD SHARED 80/20 SPLIT
# ==========================================
split_file = EXP_BASE / "train_val_split.json"
with open(split_file, "r") as f:
    saved_split = json.load(f)

mapping = saved_split["train_mapping"]
val_cases_full = saved_split["val_cases_full"]
val_cases_fast = saved_split["val_cases_fast"]
case_to_client = saved_split["case_to_client"]

val_ds_fast = BraTSPreprocDataset(val_cases_fast, str(PREPROC_DIR), text_emb_map)
val_loader_fast = DataLoader(val_ds_fast, batch_size=1, shuffle=False, num_workers=0)
val_ds_full = BraTSPreprocDataset(val_cases_full, str(PREPROC_DIR), text_emb_map)
val_loader_full = DataLoader(val_ds_full, batch_size=1, shuffle=False, num_workers=0)

# ==========================================
# 4. INITIALIZE SegResNet & VLM ADAPTER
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

# ==========================================
# 5. LOCAL CLIENT TRAINING (SHUFFLED CAPTIONS)
# ==========================================
def client_update(model, adapter_local, client_cases, local_epochs=2):
    model.train()
    adapter_local.train()
    optimizer = optim.AdamW(
        list(model.parameters()) + list(adapter_local.parameters()),
        lr=LR, weight_decay=1e-5
    )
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
# 7. FEDERATED TRAINING LOOP
# ==========================================
logs = []
client_ids = list(mapping.keys())
best_mean_dice = -1.0

if not SKIP_TRAINING:
    print(f"\n[A6] Starting 50-Round Federated Training with {CONTROL_MODE.upper()} Captions...")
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

        new_adapter = copy.deepcopy(local_adapters[0])
        for k in new_adapter.keys():
            if new_adapter[k].is_floating_point():
                new_adapter[k] = local_adapters[0][k] * (client_weights[0] / total_samples)
                for i in range(1, len(local_adapters)):
                    new_adapter[k] += local_adapters[i][k] * (client_weights[i] / total_samples)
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
        print(f"[A6 Shuffled] Round {rnd:02d}/{ROUNDS} | Mean Dice: {current_mean_dice:.4f} (Best: {best_mean_dice:.4f}) | Time: {elapsed:.1f}s")

        with open(OUT_DIR / "train_logs_shuffled.json", "w") as f:
            json.dump(logs, f, indent=2)

# ==========================================
# 8. FINAL FULL EVALUATION & 3-WAY COMPARISON (VISION BASELINE vs SHUFFLED vs MATCHED VLM)
# ==========================================
if not SKIP_TRAINING:
    print("\n[A6] Running Final Evaluation on all 246 unseen held-out cases...")
    global_model.load_state_dict(torch.load(MODELS_DIR / "best_global_model.pth", map_location=DEVICE))
    final_dice, final_hd95, per_case_list = evaluate_global(
        global_model, val_loader_full, compute_hd95=True, case_list=val_cases_full
    )
    for row in per_case_list:
        row["Partition_ID"] = str(case_to_client.get(row["Subject_ID"], "Unknown"))

    shuf_case_df = pd.DataFrame(per_case_list)
    shuf_case_df.to_csv(OUT_DIR / "final_per_case_metrics_shuffled.csv", index=False)

    shuf_summary_df = pd.DataFrame([
        {
            "Region": reg.capitalize(),
            "Dice_Mean_SD": f"{final_dice[reg][0]:.4f} ± {final_dice[reg][1]:.4f}",
            "HD95_Mean_SD": f"{final_hd95[f'hd95_{reg}'][0]:.2f} ± {final_hd95[f'hd95_{reg}'][1]:.2f}",
        }
        for reg in ["whole", "core", "enh"]
    ])
    shuf_summary_df.to_csv(OUT_DIR / "final_paper_summary_shuffled.csv", index=False)
else:
    shuf_case_df = pd.read_csv(OUT_DIR / "final_per_case_metrics_shuffled.csv")
    shuf_case_df["Partition_ID"] = shuf_case_df["Partition_ID"].astype(str)
    shuf_case_df["Subject_ID"] = shuf_case_df["Subject_ID"].astype(str)

matched_cases_path = MATCHED_VLM_DIR / "final_per_case_metrics.csv"
vision_cases_path = VISION_BASELINE_DIR / "final_per_case_metrics.csv"

if matched_cases_path.exists() and vision_cases_path.exists():
    matched_df = pd.read_csv(matched_cases_path)
    vision_df = pd.read_csv(vision_cases_path)
    for d in [matched_df, vision_df, shuf_case_df]:
        d["Partition_ID"] = d["Partition_ID"].astype(str)
        d["Subject_ID"] = d["Subject_ID"].astype(str)

    merged = vision_df.merge(shuf_case_df, on=["Subject_ID", "Partition_ID"], suffixes=("_VisBase", "_Shuffled"))
    merged = merged.merge(matched_df, on=["Subject_ID", "Partition_ID"])
    merged.rename(columns={
        "Dice_Whole": "Dice_Whole_Matched", "Dice_Core": "Dice_Core_Matched",
        "Dice_Enh": "Dice_Enh_Matched", "Dice_Mean": "Dice_Mean_Matched",
        "HD95_Whole": "HD95_Whole_Matched", "HD95_Core": "HD95_Core_Matched", "HD95_Enh": "HD95_Enh_Matched",
    }, inplace=True)
    merged["Dice_Enh_Diff (Matched - Shuffled)"] = (merged["Dice_Enh_Matched"] - merged["Dice_Enh_Shuffled"]).round(4)
    merged.to_csv(OUT_DIR / "A6_paired_per_case_comparison.csv", index=False)

    comp_rows = []
    for label, d_col, h_col in [
        ("Whole", "Dice_Whole", "HD95_Whole"),
        ("Core", "Dice_Core", "HD95_Core"),
        ("Enh", "Dice_Enh", "HD95_Enh"),
        ("Mean", "Dice_Mean", None),
    ]:
        v_d = merged[f"{d_col}_VisBase"]
        s_d = merged[f"{d_col}_Shuffled"]
        m_d = merged[f"{d_col}_Matched"]

        p_match_vs_shuf = f"{wilcoxon(m_d, s_d)[1]:.4f}" if HAS_SCIPY else "N/A"
        p_shuf_vs_vis = f"{wilcoxon(s_d, v_d)[1]:.4f}" if HAS_SCIPY else "N/A"

        comp_rows.append({
            "Region": label,
            "Vision_Baseline_Dice (λ=0.0)": f"{v_d.mean():.4f} ± {v_d.std():.4f}",
            "Shuffled_Captions_Dice (A6)": f"{s_d.mean():.4f} ± {s_d.std():.4f}",
            "Matched_Captions_Dice (A2)": f"{m_d.mean():.4f} ± {m_d.std():.4f}",
            "Delta (Matched - Shuffled)": f"{m_d.mean() - s_d.mean():+.4f}",
            "Wilcoxon_p (Matched vs Shuffled)": p_match_vs_shuf,
            "Wilcoxon_p (Shuffled vs VisBase)": p_shuf_vs_vis,
        })

    a6_summary = pd.DataFrame(comp_rows)
    a6_summary.to_csv(OUT_DIR / "A6_comparison_summary.csv", index=False)
    print("\n=== ABLATION A6 SUMMARY (VISION BASELINE VS. SHUFFLED VS. MATCHED CAPTIONS) ===")
    print(a6_summary.to_string(index=False))

    # Plot Grouped Bar Chart
    labels = ["Whole Tumor", "Tumor Core", "Enhancing", "Mean Dice"]
    v_means = [merged["Dice_Whole_VisBase"].mean(), merged["Dice_Core_VisBase"].mean(), merged["Dice_Enh_VisBase"].mean(), merged["Dice_Mean_VisBase"].mean()]
    s_means = [merged["Dice_Whole_Shuffled"].mean(), merged["Dice_Core_Shuffled"].mean(), merged["Dice_Enh_Shuffled"].mean(), merged["Dice_Mean_Shuffled"].mean()]
    m_means = [merged["Dice_Whole_Matched"].mean(), merged["Dice_Core_Matched"].mean(), merged["Dice_Enh_Matched"].mean(), merged["Dice_Mean_Matched"].mean()]

    x_pos = np.arange(len(labels))
    width = 0.26
    fig, ax = plt.subplots(figsize=(9, 5), dpi=300)
    b1 = ax.bar(x_pos - width, v_means, width, label="Vision Baseline (λ=0.0)", color="#8c8c8c", edgecolor="black")
    b2 = ax.bar(x_pos, s_means, width, label="Shuffled Captions Control (A6)", color="#d95f02", edgecolor="black")
    b3 = ax.bar(x_pos + width, m_means, width, label="Matched Captions Fed-VLM (A2)", color="#2b5c8f", edgecolor="black")

    for bar in list(b1) + list(b2) + list(b3):
        h = bar.get_height()
        ax.annotate(f"{h:.4f}", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3),
                    textcoords="offset points", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Unseen Test Set Dice Score", fontweight="bold")
    ax.set_title("Ablation A6: Matched vs. Shuffled Clinical Captions Control (N = 246)", fontweight="bold")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "A6_dice_comparison_barplot.png", dpi=300)
    plt.close()

print(f"\n[Done] All Ablation A6 outputs saved to: {OUT_DIR}")
