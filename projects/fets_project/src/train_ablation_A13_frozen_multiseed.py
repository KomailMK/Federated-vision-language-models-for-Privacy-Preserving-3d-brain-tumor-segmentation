"""
Ablation A13: Multi-Seed Frozen Adapter Initialization Replication (Seed = 123)
Addresses Round-2 Reviewer Question 5 & Detailed Comment 2c:
- Quantifies variance across random initializations of the frozen Kaiming projection
  (0.0 MB adapter payload) by replicating Ablation A3 under an independent pseudo-random
  seed (Seed = 123 -> independent frozen random matrix base W_1^(123), W_2^(123), independent
  SegResNet initialization, and independent 50-round client sampling trajectory).
- Saves checkpoints, SVD spectrum of the new frozen base, and paired N=246 comparisons
  against both Frozen A3 (Seed=42) and Vision Baseline to experiments/A13/.
"""

import copy
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from monai.losses import DiceCELoss
from src.dataset import BraTSPreprocDataset
from src.vlm_adapter import VLMAdapter
from src.round2_fl_common import (
    evaluate_global, format_target_mask, forward_segresnet_with_bottleneck,
    load_fets_env, make_segresnet, save_final_evaluation_and_comparisons,
    set_all_seeds, weighted_fedavg,
)

ROUNDS = 50
CLIENTS_PER_ROUND = 6
LOCAL_EPOCHS = 2
LR = 1e-4
VLM_LAMBDA = 0.1
SEED = 123  # Independent seed vs. Seed = 42 in Ablation A3


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"
    set_all_seeds(SEED)

    out_dir = PROJECT_ROOT / "experiments" / "A13"
    (out_dir / "models").mkdir(parents=True, exist_ok=True)
    env = load_fets_env(proj_dim=512)

    global_model = make_segresnet(device)
    m_loc = copy.deepcopy(global_model)
    adapter = VLMAdapter(in_channels=128, proj_dim=512).to(device)
    for p in adapter.parameters():
        p.requires_grad = False
    adapter.eval()
    torch.save(adapter.state_dict(), out_dir / "models" / "frozen_initial_adapter_seed123.pth")

    with torch.no_grad():
        sv = torch.linalg.svdvals((adapter.fc[3].weight @ adapter.fc[1].weight).float())
        sr_123 = float(((sv ** 2).sum() / (sv[0] ** 2)).item())
        cond_123 = float((sv[0] / sv[-1]).item())
    print(f"[A13 Frozen Seed={SEED}] Frozen Projection Stable Rank={sr_123:.2f}/128, Cond κ={cond_123:.2f}, Payload=0.0 MB")

    crit_seg = DiceCELoss(to_onehot_y=True, softmax=True, squared_pred=True)
    client_ids = list(env["mapping"].keys())
    client_datasets = {
        cid: BraTSPreprocDataset(env["mapping"][cid], str(env["preproc_dir"]), env["emb_map"])
        for cid in client_ids
    }
    best_mean_dice = -1.0
    logs = []

    for rnd in range(ROUNDS):
        selected = random.sample(client_ids, min(CLIENTS_PER_ROUND, len(client_ids)))
        local_models, weights = [], []
        global_sd = global_model.state_dict()
        t0 = time.time()

        for cid in selected:
            m_loc.load_state_dict(global_sd)
            m_loc.train()
            opt = optim.AdamW(m_loc.parameters(), lr=LR, weight_decay=1e-5)
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp, init_scale=8192.0)
            loader = DataLoader(client_datasets[cid], batch_size=1, shuffle=True, pin_memory=use_amp)

            for _ in range(LOCAL_EPOCHS):
                for batch in loader:
                    x = batch["image"].to(device, dtype=torch.float32, non_blocking=use_amp)
                    y = format_target_mask(batch["seg"].to(device, non_blocking=use_amp))
                    t_vec = batch["text_emb"].to(device, dtype=torch.float32, non_blocking=use_amp)
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        logits, bottleneck = forward_segresnet_with_bottleneck(m_loc, x)
                        seg_loss = crit_seg(logits, y)
                        v_img = adapter(bottleneck).float()
                        loss = seg_loss + VLM_LAMBDA * (1.0 - F.cosine_similarity(v_img, t_vec, dim=1).mean())
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()

            local_models.append({k: v.detach().to("cpu", copy=True) for k, v in m_loc.state_dict().items()})
            weights.append(len(env["mapping"][cid]))
            del opt

        global_model.load_state_dict(weighted_fedavg(local_models, weights))
        val_sum = evaluate_global(global_model, env["val_fast_loader"], device, compute_hd95=False)
        cur_md = float(np.mean([val_sum["whole"][0], val_sum["core"][0], val_sum["enh"][0]]))
        torch.save(global_model.state_dict(), out_dir / "models" / f"global_round_{rnd}.pth")
        if cur_md > best_mean_dice:
            best_mean_dice = cur_md
            torch.save(global_model.state_dict(), out_dir / "models" / "best_global_model.pth")

        logs.append({
            "round": rnd,
            "selected": [str(c) for c in selected],
            "stable_rank": round(sr_123, 2),
            "cond_num": round(cond_123, 2),
            "val": val_sum,
            "mean_dice": round(cur_md, 4),
            "best_mean_dice": round(best_mean_dice, 4),
            "time_s": round(time.time() - t0, 2),
        })
        with open(out_dir / "train_logs_frozen_seed123.json", "w") as f:
            json.dump(logs, f, indent=2)
        print(f"[A13 Frozen Seed={SEED}] Round {rnd+1:02d}/{ROUNDS} | Fast38={cur_md:.4f} (Best={best_mean_dice:.4f})")

    df_s123, _ = save_final_evaluation_and_comparisons("A13_frozen_seed123", out_dir, global_model, env, device)
    a3_s42_csv = env["exp_dir"] / "A3" / "final_per_case_metrics_frozen.csv"
    if a3_s42_csv.exists():
        metric_cols = [("WT", "Dice_Whole"), ("TC", "Dice_Core"), ("ET", "Dice_Enh"), ("Mean", "Dice_Mean")]
        df_s42 = pd.read_csv(a3_s42_csv, usecols=[col for _, col in metric_cols])
        ms_rows = []
        for lbl, col in metric_cols:
            m42, m123 = float(df_s42[col].mean()), float(df_s123[col].mean())
            ms_rows.append({
                "Subregion": lbl,
                "Seed42_Mean": round(m42, 4),
                "Seed123_Mean": round(m123, 4),
                "CrossSeed_Mean_SD": f"{np.mean([m42, m123]):.4f} ± {np.std([m42, m123], ddof=1):.4f}",
            })
        pd.DataFrame(ms_rows).to_csv(out_dir / "A13_frozen_multiseed_summary.csv", index=False)


if __name__ == "__main__":
    if "--self-check" in sys.argv:
        set_all_seeds(SEED)
        ad = VLMAdapter(128, 512)
        for p in ad.parameters():
            p.requires_grad = False
        assert sum(p.numel() for p in ad.parameters() if p.requires_grad) == 0
        print("[Self-Check OK] A13 Frozen Seed=123 trainable adapter params = 0")
    else:
        main()