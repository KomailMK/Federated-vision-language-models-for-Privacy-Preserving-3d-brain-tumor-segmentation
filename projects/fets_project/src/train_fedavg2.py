# src/train_fedavg2.py
import os
import sys
import time
import copy
import random
import json
import time
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

# Ensure project root is in sys.path so 'from src...' works from any directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from monai.networks.nets import SegResNet
from monai.losses import DiceCELoss

from src.dataset import BraTSPreprocDataset
from src.vlm_adapter import VLMAdapter
from src.eval_metrics import dice_score, hausdorff95



ROUNDS = 50
CLIENTS_PER_ROUND = 6
LOCAL_EPOCHS = 2 # Number of local training epochs per round, adjust as needed for your ablation study
LR = 1e-4
BATCH_SIZE = 1
VLM_LAMBDA = 0.1  # Sweep (e.g., 0.0, 0.05, 0.1, 0.2) for your paper's ablation study
PROJ_DIM = 512

# ==========================================
# 1. CONFIGURATION & HYPERPARAMETERS
# ==========================================
SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
PREPROC_DIR = PROJECT_ROOT / "data_preproc"
CLIENTS_CSV = (SRC_DIR / "clients.csv") if (SRC_DIR / "clients.csv").exists() else (PROJECT_ROOT / "clients.csv")

# Automatically find non-empty text_embeddings.json in src/, project root, or data_preproc/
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

OUT_DIR = PROJECT_ROOT / "experiments" / f"run_lambda_{VLM_LAMBDA}_ep_{LOCAL_EPOCHS}"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR = OUT_DIR / "models"; MODELS_DIR.mkdir(exist_ok=True)
FIG_DIR = OUT_DIR / "figures"; FIG_DIR.mkdir(exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42
torch.manual_seed(SEED)
random.seed(SEED)
np.random.seed(SEED)

# Point train_val_split.json to the main experiments folder so all runs share the exact same 80/20 split!
split_file = PROJECT_ROOT / "experiments" / "train_val_split.json"


# ==========================================
# 2. SAFE TEXT EMBEDDING LOADER (PREVENTS KEYERROR)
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
        elif isinstance(initial_data, list):
            for item in initial_data:
                if isinstance(item, dict):
                    k = item.get("case_id") or item.get("Subject_ID") or item.get("id")
                    vec = item.get("embedding") or item.get("text_emb")
                    if k is not None and vec is not None:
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
print(f"[Info] Loaded {len(raw_text_emb)} text embeddings from {TEXT_EMB_FILE} (missing keys safely fallback to zero vector).")

# ==========================================
# 3. GOLD STANDARD: STRATIFIED 80/20 HELD-OUT SPLIT
# ==========================================
df = pd.read_csv(CLIENTS_CSV)
raw_mapping = df.groupby("Partition_ID")["Subject_ID"].apply(list).to_dict()
available_set = {p.stem for p in Path(PREPROC_DIR).glob("*.npz")}



if split_file.exists():
    # Load existing split so all ablation runs use the exact same patients
    with open(split_file, "r") as f:
        saved_split = json.load(f)
    mapping = saved_split["train_mapping"]
    val_cases_full = saved_split["val_cases_full"]
    val_cases_fast = saved_split["val_cases_fast"]
    case_to_client = saved_split["case_to_client"]
    print(f"[Info] Loaded existing 80/20 split from {split_file}")
else:
    mapping = {}          # 80% Training cases per client
    val_cases_full = []   # 20% Unseen Held-Out Validation cases (~250 cases)
    val_cases_fast = []   # Stratified ~40-case subset for fast per-round monitoring
    case_to_client = {}
    rng = random.Random(SEED)

    for cid, cases in sorted(raw_mapping.items(), key=lambda x: int(x[0]) if str(x[0]).isdigit() else str(x[0])):
        valid_c = sorted([c for c in cases if c in available_set])
        if not valid_c:
            continue
        for c in valid_c:
            case_to_client[c] = str(cid)

        rng.shuffle(valid_c)

        # Hold out 20% from each client (if client has >= 5 cases, hold out at least 1)
        n_val = max(1, int(round(len(valid_c) * 0.20))) if len(valid_c) >= 5 else 0
        if n_val > 0:
            client_val = valid_c[:n_val]
            client_train = valid_c[n_val:]
            val_cases_full.extend(client_val)
            # Take up to 2 cases per client for the fast per-round validation loader
            val_cases_fast.extend(client_val[:min(2, len(client_val))])
            mapping[str(cid)] = client_train
        else:
            mapping[str(cid)] = valid_c

    with open(split_file, "w") as f:
        json.dump({
            "train_mapping": mapping,
            "val_cases_full": val_cases_full,
            "val_cases_fast": val_cases_fast,
            "case_to_client": case_to_client
        }, f, indent=2)
    print(f"[Info] Saved new stratified 80/20 split to {split_file}")

total_train = sum(len(v) for v in mapping.values())
print(f"[Info] Split Summary -> Train: {total_train} cases ({len(mapping)} clients) | "
      f"Unseen Val (Full): {len(val_cases_full)} cases | Per-Round Val (Fast): {len(val_cases_fast)} cases")

# Fast validation loader (used every round) & Full validation loader (used at end for paper metrics)
val_ds_fast = BraTSPreprocDataset(val_cases_fast, str(PREPROC_DIR), text_emb_map)
val_loader_fast = DataLoader(val_ds_fast, batch_size=1, shuffle=False, num_workers=0)

val_ds_full = BraTSPreprocDataset(val_cases_full, str(PREPROC_DIR), text_emb_map)
val_loader_full = DataLoader(val_ds_full, batch_size=1, shuffle=False, num_workers=0)


# ==========================================
# 4. INITIALIZE MONAI SegResNet & VLM ADAPTER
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
# 5. LOCAL CLIENT TRAINING
# ==========================================
def client_update(model, adapter_local, client_cases, local_epochs=1):
    model.train()
    adapter_local.train()
    optimizer = optim.AdamW(
        list(model.parameters()) + list(adapter_local.parameters()),
        lr=LR,
        weight_decay=1e-5
    )
    # Lower init_scale (8192.0 instead of 65536.0) prevents GradScaler from 
    # overflowing and skipping the first batches of every federated client call
    scaler = torch.amp.GradScaler("cuda", init_scale=8192.0)
    
    ds = BraTSPreprocDataset(client_cases, str(PREPROC_DIR), text_emb_map)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    for epoch in range(local_epochs):
        for batch in loader:
            x = batch["image"].to(DEVICE).float()
            y = format_target_mask(batch["seg"].to(DEVICE))

            # set_to_none=True lowers peak VRAM and speeds up zeroing
            optimizer.zero_grad(set_to_none=True)
            
            with torch.amp.autocast("cuda"):
                logits, bottleneck = forward_segresnet_with_bottleneck(model, x)
                seg_loss = criterion_seg(logits, y)

                vlm_loss = 0.0
                if bottleneck is not None and "text_emb" in batch:
                    # Cast img_vec to .float() (FP32) before F.normalize 
                    # so eps=1e-12 and vector norm sums never underflow/overflow in FP16
                    img_vec = adapter_local(bottleneck).float()
                    img_vec = nn.functional.normalize(img_vec, dim=1)
                    
                    text_vec = batch["text_emb"].to(DEVICE).float()
                    text_vec = nn.functional.normalize(text_vec, dim=1)
                    vlm_loss = 1.0 - (img_vec * text_vec).sum(dim=1).mean()

                loss = seg_loss + VLM_LAMBDA * vlm_loss

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

    # Delete local training states FIRST so empty_cache() actually frees VRAM
    del optimizer, scaler, loss, seg_loss, logits, bottleneck
    torch.cuda.empty_cache()
    
    # print("Client Round Completed!")

    # Clone state_dicts to CPU so multiple clients don't overwrite shared GPU memory
    model_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    adapter_weights = {k: v.detach().cpu().clone() for k, v in adapter_local.state_dict().items()}

    return model_weights, adapter_weights, len(client_cases)


# ==========================================
# 6. EVALUATION FUNCTIONS (FAST & FULL PAPER)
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

        # Remap predicted class 3 back to BraTS label 4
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
# 7. FEDERATED TRAINING LOOP (FedAvg)
# ==========================================
logs = []
client_ids = list(mapping.keys())
best_mean_dice = -1.0

for rnd in range(ROUNDS):
    selected = random.sample(client_ids, min(CLIENTS_PER_ROUND, len(client_ids)))
    local_states = []
    local_adapters = []
    client_weights = []
    start = time.time()

    for cid in selected:
        cases = mapping[cid]
        local_model = copy.deepcopy(global_model)
        local_adapter = copy.deepcopy(adapter)
        w_model, w_adapter, n_samples = client_update(
            local_model, local_adapter, cases, local_epochs=LOCAL_EPOCHS
        )
        local_states.append(w_model)
        local_adapters.append(w_adapter)
        client_weights.append(n_samples)

    # Sample-weighted FedAvg for SegResNet
    total_samples = sum(client_weights)
    new_state = copy.deepcopy(local_states[0])
    for k in new_state.keys():
        if new_state[k].is_floating_point():
            new_state[k] = local_states[0][k] * (client_weights[0] / total_samples)
            for i in range(1, len(local_states)):
                new_state[k] += local_states[i][k] * (client_weights[i] / total_samples)
    global_model.load_state_dict(new_state)

    # Sample-weighted FedAvg for VLMAdapter
    new_adapter = copy.deepcopy(local_adapters[0])
    for k in new_adapter.keys():
        if new_adapter[k].is_floating_point():
            new_adapter[k] = local_adapters[0][k] * (client_weights[0] / total_samples)
            for i in range(1, len(local_adapters)):
                new_adapter[k] += local_adapters[i][k] * (client_weights[i] / total_samples)
    adapter.load_state_dict(new_adapter)

    # Fast Per-Round Evaluation on Stratified Unseen Subset
    val_summary = evaluate_global(global_model, val_loader_fast, compute_hd95=False)
    current_mean_dice = float(np.mean([val_summary["whole"][0], val_summary["core"][0], val_summary["enh"][0]]))

    # Save round checkpoint & track best global model
    torch.save(global_model.state_dict(), MODELS_DIR / f"global_round_{rnd}.pth")
    torch.save(adapter.state_dict(), MODELS_DIR / f"adapter_round_{rnd}.pth")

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
    print(f"Round {rnd:02d}/{ROUNDS} | Mean Dice: {current_mean_dice:.4f} (Best: {best_mean_dice:.4f}) | "
          f"Val: {val_summary} | Time: {elapsed:.1f}s")

    with open(OUT_DIR / "train_logs.json", "w") as f:
        json.dump(logs, f, indent=2)
    
# ==========================================
# 8. FINAL FULL EVALUATION (~250 UNSEEN CASES FOR PAPER)
# ==========================================
print("\nRunning Final Full Evaluation on all unseen held-out cases (Dice + HD95)...")
global_model.load_state_dict(torch.load(MODELS_DIR / "best_global_model.pth", map_location=DEVICE))

final_dice, final_hd95, per_case_list = evaluate_global(
    global_model, val_loader_full, compute_hd95=True, case_list=val_cases_full
)

# Attach Client ID to each validation case for client-level fairness plots
for row in per_case_list:
    row["Partition_ID"] = case_to_client.get(row["Subject_ID"], "Unknown")

per_case_df = pd.DataFrame(per_case_list)
per_case_df.to_csv(OUT_DIR / "final_per_case_metrics.csv", index=False)

summary_df = pd.DataFrame([
    {
        "Region": reg.capitalize(),
        "Dice_Mean_SD": f"{final_dice[reg][0]:.4f} ± {final_dice[reg][1]:.4f}",
        "HD95_Mean_SD": f"{final_hd95[f'hd95_{reg}'][0]:.2f} ± {final_hd95[f'hd95_{reg}'][1]:.2f}",
    }
    for reg in ["whole", "core", "enh"]
])
summary_df.to_csv(OUT_DIR / "final_paper_summary.csv", index=False)

print("\n=== FINAL HELD-OUT TEST RESULTS (20% UNSEEN SPLIT) ===")
print(summary_df.to_string(index=False))
print(f"\nSaved per-case scores to: {OUT_DIR / 'final_per_case_metrics.csv'}")
print(f"Saved paper summary table to: {OUT_DIR / 'final_paper_summary.csv'}")

# ==========================================
# 9. AUTO-SAVE RUN FIGURES INTO FIG_DIR
# ==========================================


rounds_x = [entry["round"] + 1 for entry in logs]
plt.figure(figsize=(9, 5), dpi=300)
plt.plot(rounds_x, [e["val"]["whole"][0] for e in logs], label="Whole Tumor (WT)", linestyle="--", alpha=0.8)
plt.plot(rounds_x, [e["val"]["core"][0] for e in logs], label="Tumor Core (TC)", linestyle="--", alpha=0.8)
plt.plot(rounds_x, [e["val"]["enh"][0] for e in logs], label="Enhancing Tumor (ET)", linestyle="--", alpha=0.8)
plt.plot(rounds_x, [e["mean_dice"] for e in logs], label="Mean Dice", color="black", linewidth=2.2)
plt.title(f"Federated Training Convergence (VLM λ = {VLM_LAMBDA})", fontweight="bold")
plt.xlabel("Communication Round", fontweight="bold")
plt.ylabel("Validation Dice Score", fontweight="bold")
plt.grid(True, linestyle=":", alpha=0.6)
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(FIG_DIR / f"training_convergence_lam_{VLM_LAMBDA}_ep_{LOCAL_EPOCHS}.png", dpi=300)
plt.close()

plt.figure(figsize=(7, 4.5), dpi=300)
per_case_df[["Dice_Whole", "Dice_Core", "Dice_Enh", "Dice_Mean"]].boxplot(grid=False)
plt.title(f"Unseen Test Set Dice Distribution (λ = {VLM_LAMBDA}, N = {len(per_case_df)})", fontweight="bold")
plt.ylabel("Dice Similarity Coefficient", fontweight="bold")
plt.xticks([1, 2, 3, 4], ["Whole Tumor", "Tumor Core", "Enhancing", "Mean Dice"])
plt.grid(axis="y", linestyle=":", alpha=0.6)
plt.tight_layout()
plt.savefig(FIG_DIR / f"final_test_boxplot_lam_{VLM_LAMBDA}_ep_{LOCAL_EPOCHS}.png", dpi=300)
plt.close()
print(f"Saved run plots to: {FIG_DIR}")