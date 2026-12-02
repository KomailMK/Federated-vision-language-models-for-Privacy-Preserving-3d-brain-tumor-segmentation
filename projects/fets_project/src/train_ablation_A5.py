import copy
import json
import math
import random
import sys
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader

try:
    from scipy.stats import wilcoxon
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from monai.losses import DiceCELoss
from monai.networks.nets import SegResNet

from src.dataset import BraTSPreprocDataset
from src.eval_metrics import dice_score, hausdorff95
from src.vlm_adapter import VLMAdapter

print("=" * 60)
print(" ABLATION A5: DP-FedAvg on VLM Adapter Updates")
print("=" * 60)

# ==========================================
# 1. CONFIGURATION & HYPERPARAMETERS
# ==========================================
ROUNDS = 50
CLIENTS_PER_ROUND = 6
LOCAL_EPOCHS = 2  # Adjust according to preference
LR = 1e-4
BATCH_SIZE = 1
VLM_LAMBDA = 0.1  # Weight for VLM loss in total loss computation (default: 0.1)
PROJ_DIM = 512

# Differential Privacy Parameters
DP_C = 1.0        # Max L2 norm for clipping client updates
DP_SIGMA = 0.05   # Noise multiplier
SKIP_TRAINING = False

print(f"[Config] Rounds: {ROUNDS}, Clients/Round: {CLIENTS_PER_ROUND}, Epochs: {LOCAL_EPOCHS}")
print(f"[Config] VLM Lambda: {VLM_LAMBDA}, DP Clipping Norm (C): {DP_C}, DP Noise (Sigma): {DP_SIGMA}")

PREPROC_DIR = PROJECT_ROOT / "data_preproc"
PREPROC_DIR_STR = str(PREPROC_DIR)

OUT_DIR = PROJECT_ROOT / "experiments" / "A5"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR = OUT_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)

# Baseline for comparison (standard A2 Trainable run)
BASELINE_RUN_DIR = PROJECT_ROOT / "experiments" / f"run_lambda_{VLM_LAMBDA}_ep_{LOCAL_EPOCHS}"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_CUDA = DEVICE == "cuda"
SEED = 42
torch.manual_seed(SEED)
random.seed(SEED)
np.random.seed(SEED)
print(f"[Info] Running on device: {DEVICE.upper()} with Seed: {SEED}")


class SafeEmbDict(dict):
    def __init__(self, initial_data=None, dim=512):
        super().__init__()
        self.default_vec = [0.0] * dim
        if isinstance(initial_data, dict):
            for k, v in initial_data.items():
                vec = v.get("embedding", v.get("text_emb", v)) if isinstance(v, dict) else v
                k_str = str(k).strip()
                self[k_str] = vec
                clean_k = Path(k_str).stem.replace(".nii", "")
                if clean_k != k_str:
                    self[clean_k] = vec

    def __getitem__(self, key):
        k_str = str(key).strip()
        if k_str in self:
            return super().__getitem__(k_str)
        clean_key = Path(k_str).stem.replace(".nii", "")
        if clean_key in self:
            return super().__getitem__(clean_key)
        return self.default_vec


def forward_segresnet_with_bottleneck(model, x):
    bottleneck, down_x = model.encode(x)
    down_x.reverse()
    return model.decode(bottleneck, down_x), bottleneck


def format_target_mask(y):
    y = y.long()
    y[y == 4] = 3
    y.clamp_(min=0, max=3)
    if y.ndim == 4:
        y = y.unsqueeze(1)
    return y


def clone_state_dict_cpu(module):
    return {k: v.detach().to("cpu", copy=True) for k, v in module.state_dict().items()}


def fedavg_aggregate(state_dicts, weights):
    total_samples = float(sum(weights))
    scales = [w / total_samples for w in weights]
    agg_state = {}
    for k, v0 in state_dicts[0].items():
        if v0.is_floating_point():
            acc = v0 * scales[0]
            for state, scale in zip(state_dicts[1:], scales[1:]):
                acc.add_(state[k], alpha=scale)
            agg_state[k] = acc
        else:
            agg_state[k] = v0.clone()
    return agg_state


def dp_fedavg_adapter_step(global_adapter_state, local_adapters, client_weights, float_keys, clip_c, sigma):
    """Applies in-place clipped + Gaussian-noised FedAvg updates to global_adapter_state."""
    total_samples = float(sum(client_weights))
    noise_std = sigma * clip_c
    aggregated_delta = {k: torch.zeros_like(global_adapter_state[k]) for k in float_keys}

    for local_adapter_w, n_samples in zip(local_adapters, client_weights):
        weight = n_samples / total_samples
        sq_sum = 0.0

        # Compute per-client delta in-place and accumulate squared L2 norm without extra tensor copies
        for k in float_keys:
            delta_k = local_adapter_w[k]
            delta_k.sub_(global_adapter_state[k])
            flat = delta_k.reshape(-1)
            sq_sum += float(torch.dot(flat, flat))

        clip_factor = max(1.0, math.sqrt(sq_sum) / clip_c)

        # Clip, inject Gaussian noise (preserving exact key order), and weight-accumulate
        for k in float_keys:
            delta_k = local_adapter_w[k]
            if clip_factor > 1.0:
                delta_k.div_(clip_factor)
            noise = torch.normal(
                mean=0.0,
                std=noise_std,
                size=delta_k.size(),
                device=delta_k.device,
                dtype=delta_k.dtype,
            )
            delta_k.add_(noise)
            aggregated_delta[k].add_(delta_k, alpha=weight)

    for k in float_keys:
        global_adapter_state[k].add_(aggregated_delta[k])


def client_update(model, adapter_local, client_cases, criterion_seg, text_emb_map, local_epochs=2):
    model.train()
    adapter_local.train()
    optimizer = optim.AdamW(
        (*model.parameters(), *adapter_local.parameters()),
        lr=LR,
        weight_decay=1e-5,
    )
    scaler = torch.amp.GradScaler("cuda", init_scale=8192.0, enabled=USE_CUDA)

    ds = BraTSPreprocDataset(client_cases, PREPROC_DIR_STR, text_emb_map)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=USE_CUDA)

    for _ in range(local_epochs):
        for batch in loader:
            x = batch["image"].to(DEVICE, non_blocking=USE_CUDA).float()
            y = format_target_mask(batch["seg"].to(DEVICE, non_blocking=USE_CUDA))
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=USE_CUDA):
                logits, bottleneck = forward_segresnet_with_bottleneck(model, x)
                seg_loss = criterion_seg(logits, y)
                if VLM_LAMBDA > 0.0 and bottleneck is not None and "text_emb" in batch:
                    img_vec = F.normalize(adapter_local(bottleneck).float(), dim=1)
                    text_vec = F.normalize(batch["text_emb"].to(DEVICE, non_blocking=USE_CUDA).float(), dim=1)
                    vlm_loss = 1.0 - (img_vec * text_vec).sum(dim=1).mean()
                    loss = seg_loss + VLM_LAMBDA * vlm_loss
                else:
                    loss = seg_loss

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

    model_weights = clone_state_dict_cpu(model)
    adapter_weights = clone_state_dict_cpu(adapter_local)
    del optimizer, scaler, loss, seg_loss, logits, bottleneck
    if USE_CUDA:
        torch.cuda.empty_cache()

    return model_weights, adapter_weights, len(client_cases)


@torch.inference_mode()
def evaluate_global(model, loader, compute_hd95=False, case_list=None):
    model.eval()
    dices = {"whole": [], "core": [], "enh": []}
    hd95s = {"whole": [], "core": [], "enh": []}
    per_case_records = []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for idx, batch in enumerate(loader):
            x = batch["image"].to(DEVICE, non_blocking=USE_CUDA).float()
            pred = model(x).argmax(dim=1).to(torch.uint8).cpu().numpy()[0]
            gt = batch["seg"].numpy()[0]
            pred[pred == 3] = 4

            d_w = dice_score(pred, gt, class_id=1)
            d_c = dice_score(pred, gt, class_id=2)
            d_e = dice_score(pred, gt, class_id=4)
            dices["whole"].append(d_w)
            dices["core"].append(d_c)
            dices["enh"].append(d_e)

            if compute_hd95:
                h_w = hausdorff95(pred, gt, class_id=1)
                h_c = hausdorff95(pred, gt, class_id=2)
                h_e = hausdorff95(pred, gt, class_id=4)
                hd95s["whole"].append(h_w)
                hd95s["core"].append(h_c)
                hd95s["enh"].append(h_e)
                per_case_records.append({
                    "Subject_ID": case_list[idx] if case_list else f"case_{idx}",
                    "Dice_Whole": round(d_w, 4),
                    "Dice_Core": round(d_c, 4),
                    "Dice_Enh": round(d_e, 4),
                    "Dice_Mean": round(float((d_w + d_c + d_e) / 3.0), 4),
                    "HD95_Whole": round(h_w, 2),
                    "HD95_Core": round(h_c, 2),
                    "HD95_Enh": round(h_e, 2),
                })

    summary = {k: (float(np.mean(v)), float(np.std(v))) for k, v in dices.items()}
    if compute_hd95:
        hd_summary = {f"hd95_{k}": (float(np.mean(v)), float(np.std(v))) for k, v in hd95s.items()}
        return summary, hd_summary, per_case_records
    return summary


# ==========================================
# 2-7. SETUP, DP-FEDAVG TRAINING & FINAL EVALUATION
# ==========================================
if not SKIP_TRAINING:
    print("[Info] Searching for text embeddings...")
    TEXT_EMB_FILE = next(
        (
            candidate
            for candidate in (
                SRC_DIR / "text_embeddings.json",
                PROJECT_ROOT / "text_embeddings.json",
                PREPROC_DIR / "text_embeddings.json",
            )
            if candidate.exists() and candidate.stat().st_size > 2
        ),
        None,
    )
    if TEXT_EMB_FILE is None:
        raise FileNotFoundError("Could not find text_embeddings.json.")

    with open(TEXT_EMB_FILE, "r", encoding="utf-8") as f:
        raw_text_emb = json.load(f)
    text_emb_map = SafeEmbDict(raw_text_emb, dim=PROJ_DIM)
    print(f"[Success] Loaded {len(raw_text_emb)} 512-D text embeddings from {TEXT_EMB_FILE.name}.")

    print("[Info] Loading Stratified 80/20 Client Split...")
    split_file = PROJECT_ROOT / "experiments" / "train_val_split.json"
    with open(split_file, "r", encoding="utf-8") as f:
        saved_split = json.load(f)

    mapping = saved_split["train_mapping"]
    val_cases_full = saved_split["val_cases_full"]
    val_cases_fast = saved_split["val_cases_fast"]
    case_to_client = saved_split["case_to_client"]

    total_train = sum(len(v) for v in mapping.values())
    print(f"[Success] Split maps {total_train} Train cases across {len(mapping)} clients.")
    print(f"[Success] Held-out Unseen Validation Set: {len(val_cases_full)} cases.")

    val_ds_fast = BraTSPreprocDataset(val_cases_fast, PREPROC_DIR_STR, text_emb_map)
    val_loader_fast = DataLoader(val_ds_fast, batch_size=1, shuffle=False, num_workers=0, pin_memory=USE_CUDA)
    val_ds_full = BraTSPreprocDataset(val_cases_full, PREPROC_DIR_STR, text_emb_map)
    val_loader_full = DataLoader(val_ds_full, batch_size=1, shuffle=False, num_workers=0, pin_memory=USE_CUDA)

    print("[Info] Initializing MONAI SegResNet (Main Branch) and VLM Adapter (Text Branch)...")
    global_model = SegResNet(
        spatial_dims=3,
        init_filters=16,
        in_channels=4,
        out_channels=4,
        dropout_prob=0.2,
        blocks_down=(1, 2, 2, 4),
        blocks_up=(1, 1, 1),
    ).to(DEVICE)
    adapter = VLMAdapter(in_channels=128, proj_dim=PROJ_DIM).to(DEVICE)
    criterion_seg = DiceCELoss(to_onehot_y=True, softmax=True, squared_pred=True)

    # Allocate reusable local workspaces once (avoids 300 GPU deepcopies & keeps RNG identical)
    local_model = copy.deepcopy(global_model)
    local_adapter = copy.deepcopy(adapter)
    global_state = clone_state_dict_cpu(global_model)
    global_adapter_state = clone_state_dict_cpu(adapter)
    adapter_float_keys = [k for k, v in global_adapter_state.items() if v.is_floating_point()]

    logs = []
    client_ids = list(mapping.keys())
    best_mean_dice = -1.0

    print("\n[Info] Starting DP-FedAvg Training Loop for 50 Rounds...")
    for rnd in range(ROUNDS):
        selected = random.sample(client_ids, min(CLIENTS_PER_ROUND, len(client_ids)))
        local_states, local_adapters, client_weights = [], [], []
        start = time.time()

        for cid in selected:
            local_model.load_state_dict(global_state)
            local_adapter.load_state_dict(global_adapter_state)
            w_model, w_adapter, n_samples = client_update(
                local_model, local_adapter, mapping[cid], criterion_seg, text_emb_map, local_epochs=LOCAL_EPOCHS
            )
            local_states.append(w_model)
            local_adapters.append(w_adapter)
            client_weights.append(n_samples)

        # 1. Standard FedAvg for SegResNet (Main Task)
        global_state = fedavg_aggregate(local_states, client_weights)
        global_model.load_state_dict(global_state)

        # 2. Differential Privacy FedAvg (DP-FedAvg) for VLM Adapter
        dp_fedavg_adapter_step(
            global_adapter_state,
            local_adapters,
            client_weights,
            adapter_float_keys,
            clip_c=DP_C,
            sigma=DP_SIGMA,
        )
        adapter.load_state_dict(global_adapter_state)

        # Evaluate
        val_summary = evaluate_global(global_model, val_loader_fast, compute_hd95=False)
        current_mean_dice = float((val_summary["whole"][0] + val_summary["core"][0] + val_summary["enh"][0]) / 3.0)

        torch.save(global_state, MODELS_DIR / f"global_round_{rnd}.pth")
        if current_mean_dice > best_mean_dice:
            best_mean_dice = current_mean_dice
            torch.save(global_state, MODELS_DIR / "best_global_model.pth")
            torch.save(global_adapter_state, MODELS_DIR / "best_adapter.pth")

        elapsed = time.time() - start
        logs.append({
            "round": rnd,
            "selected": [str(c) for c in selected],
            "val": val_summary,
            "mean_dice": round(current_mean_dice, 4),
            "best_mean_dice": round(best_mean_dice, 4),
            "time_s": round(elapsed, 2),
        })
        print(
            f"[A5 DP-Adapter] Round {rnd:02d}/{ROUNDS} | Mean Dice: {current_mean_dice:.4f} "
            f"(Best: {best_mean_dice:.4f}) | Time: {elapsed:.1f}s"
        )

        with open(OUT_DIR / "train_logs_dp.json", "w", encoding="utf-8") as f:
            json.dump(logs, f, indent=2)

    del local_model, local_adapter
    if USE_CUDA:
        torch.cuda.empty_cache()

    print("\n[A5] Running Final Evaluation on all 246 unseen held-out cases...")
    best_weights = torch.load(MODELS_DIR / "best_global_model.pth", map_location="cpu", weights_only=True)
    global_model.load_state_dict(best_weights)
    del best_weights

    final_dice, final_hd95, per_case_list = evaluate_global(
        global_model, val_loader_full, compute_hd95=True, case_list=val_cases_full
    )
    for row in per_case_list:
        row["Partition_ID"] = str(case_to_client.get(row["Subject_ID"], "Unknown"))

    dp_case_df = pd.DataFrame(per_case_list)
    dp_case_df.to_csv(OUT_DIR / "final_per_case_metrics_dp.csv", index=False)

    dp_summary_df = pd.DataFrame([
        {
            "Region": reg.capitalize(),
            "Dice_Mean_SD": f"{final_dice[reg][0]:.4f} ± {final_dice[reg][1]:.4f}",
            "HD95_Mean_SD": f"{final_hd95[f'hd95_{reg}'][0]:.2f} ± {final_hd95[f'hd95_{reg}'][1]:.2f}",
        }
        for reg in ("whole", "core", "enh")
    ])
    dp_summary_df.to_csv(OUT_DIR / "final_paper_summary_dp.csv", index=False)
else:
    dp_case_df = pd.read_csv(OUT_DIR / "final_per_case_metrics_dp.csv")
    dp_case_df["Partition_ID"] = dp_case_df["Partition_ID"].astype(str)
    dp_case_df["Subject_ID"] = dp_case_df["Subject_ID"].astype(str)


# ==========================================
# 8. ABLATION COMPARISON TABLES & PLOTS
# ==========================================
print("\n[A5] Generating Standard vs. DP-SGD Adapter Comparison Tables & Plots...")
baseline_cases_path = BASELINE_RUN_DIR / "final_per_case_metrics.csv"

if baseline_cases_path.exists():
    baseline_case_df = pd.read_csv(baseline_cases_path)
    baseline_case_df["Partition_ID"] = baseline_case_df["Partition_ID"].astype(str)
    baseline_case_df["Subject_ID"] = baseline_case_df["Subject_ID"].astype(str)

    merged = pd.merge(
        baseline_case_df,
        dp_case_df,
        on=["Subject_ID", "Partition_ID"],
        suffixes=("_Standard", "_DP"),
    )
    merged["Dice_Mean_Diff (DP - Standard)"] = (
        merged["Dice_Mean_DP"] - merged["Dice_Mean_Standard"]
    ).round(4)
    merged.to_csv(OUT_DIR / "A5_paired_per_case_comparison.csv", index=False)

    comparison_rows = []
    t_means, s_means = [], []
    for label, d_col, h_col in (
        ("Whole", "Dice_Whole", "HD95_Whole"),
        ("Core", "Dice_Core", "HD95_Core"),
        ("Enh", "Dice_Enh", "HD95_Enh"),
        ("Mean", "Dice_Mean", None),
    ):
        t_d = merged[f"{d_col}_Standard"]
        s_d = merged[f"{d_col}_DP"]
        tm, sm = float(t_d.mean()), float(s_d.mean())
        t_means.append(tm)
        s_means.append(sm)
        p_val_str = f"{wilcoxon(t_d, s_d)[1]:.4f}" if HAS_SCIPY else "N/A"

        if h_col is not None:
            t_h = merged[f"{h_col}_Standard"]
            s_h = merged[f"{h_col}_DP"]
        else:
            t_h = merged[["HD95_Whole_Standard", "HD95_Core_Standard", "HD95_Enh_Standard"]].mean(axis=1)
            s_h = merged[["HD95_Whole_DP", "HD95_Core_DP", "HD95_Enh_DP"]].mean(axis=1)

        t_hm, s_hm = float(t_h.mean()), float(s_h.mean())
        comparison_rows.append({
            "Region": label,
            "Standard_Adapter_Dice": f"{tm:.4f} ± {t_d.std():.4f}",
            "DP_Adapter_Dice": f"{sm:.4f} ± {s_d.std():.4f}",
            "Dice_Delta (DP - Standard)": f"{sm - tm:+.4f}",
            "Wilcoxon_p_value": p_val_str,
            "Standard_HD95": f"{t_hm:.2f} ± {t_h.std():.2f}",
            "DP_HD95": f"{s_hm:.2f} ± {s_h.std():.2f}",
            "HD95_Delta (DP - Standard)": f"{s_hm - t_hm:+.2f}",
        })

    a5_summary_df = pd.DataFrame(comparison_rows)
    a5_summary_df.to_csv(OUT_DIR / "A5_comparison_summary.csv", index=False)
    print("\n=== ABLATION A5 SUMMARY (STANDARD VS. DP-SGD ADAPTER) ===")
    print(a5_summary_df.to_string(index=False))

    # Plot Grouped Bar Chart
    labels = ["Whole Tumor", "Tumor Core", "Enhancing", "Mean Dice"]
    x_pos = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    b1 = ax.bar(x_pos - width / 2, t_means, width, label="Standard Adapter", color="#2b5c8f", edgecolor="black")
    b2 = ax.bar(
        x_pos + width / 2,
        s_means,
        width,
        label=f"DP Adapter (C={DP_C}, σ={DP_SIGMA})",
        color="#66a61e",
        edgecolor="black",
    )

    for bar in (*b1, *b2):
        h = bar.get_height()
        ax.annotate(
            f"{h:.4f}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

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
        with open(trainable_logs_path, "r", encoding="utf-8") as f:
            t_logs = json.load(f)
        with open(OUT_DIR / "train_logs_dp.json", "r", encoding="utf-8") as f:
            s_logs = json.load(f)
        rounds_x = [e["round"] + 1 for e in s_logs]
        plt.figure(figsize=(9, 5), dpi=300)
        plt.plot(rounds_x, [e["mean_dice"] for e in t_logs], label="Standard Adapter", color="#2b5c8f", linewidth=2.2)
        plt.plot(rounds_x, [e["mean_dice"] for e in s_logs], label="DP Adapter", color="#66a61e", linestyle="--", linewidth=2.2)
        plt.title("Ablation A5: Federated Convergence (Standard vs. DP-SGD)", fontweight="bold")
        plt.xlabel("Communication Round", fontweight="bold")
        plt.ylabel("Validation Mean Dice", fontweight="bold")
        plt.grid(True, linestyle=":", alpha=0.6)
        plt.legend(loc="lower right")
        plt.tight_layout()
        plt.savefig(FIG_DIR / "A5_convergence_comparison.png", dpi=300)
        plt.close()

print(f"\n[Done] All Ablation A5 outputs saved to: {OUT_DIR}")