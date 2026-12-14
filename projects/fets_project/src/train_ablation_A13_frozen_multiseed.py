import json
import random
import sys
import time
from pathlib import Path

import math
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
    models_dir = out_dir / "models"
    log_path = out_dir / "train_logs_frozen_seed123.json"
    models_dir.mkdir(parents=True, exist_ok=True)
    env = load_fets_env(proj_dim=512)


    global_model = make_segresnet(device)
    adapter = VLMAdapter(in_channels=128, proj_dim=512).to(device)
    adapter.requires_grad_(False)
    adapter.eval()
    torch.save(adapter.state_dict(), models_dir / "frozen_initial_adapter_seed123.pth")

    m_loc = copy.deepcopy(global_model)
    loc_params = list(m_loc.parameters())

    with torch.inference_mode():
        sv = torch.linalg.svdvals((adapter.fc[3].weight @ adapter.fc[1].weight).float())
        sr_123 = (sv.square().sum() / sv[0].square()).item()
        cond_123 = (sv[0] / sv[-1]).item()
    sr_123_r, cond_123_r = round(sr_123, 2), round(cond_123, 2)
    print(f"[A13 Frozen Seed={SEED}] Frozen Projection Stable Rank={sr_123:.2f}/128, Cond κ={cond_123:.2f}, Payload=0.0 MB")


    mapping = env["mapping"]
    client_ids = list(mapping.keys())
    preproc_str = str(env["preproc_dir"])
    client_loaders = {
        cid: DataLoader(
            BraTSPreprocDataset(mapping[cid], preproc_str, env["emb_map"]),
            batch_size=1, shuffle=True, pin_memory=use_amp,
        )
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
            opt = optim.AdamW(loc_params, lr=LR, weight_decay=1e-5)
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp, init_scale=8192.0)
            loader = DataLoader(BraTSPreprocDataset(env["mapping"][cid], str(env["preproc_dir"]), env["emb_map"]), batch_size=1, shuffle=True)

            for _ in range(LOCAL_EPOCHS):
                for batch in client_loaders[cid]:
                    x = batch["image"].to(device, dtype=torch.float32, non_blocking=use_amp)
                    y = format_target_mask(batch["seg"].to(device, non_blocking=use_amp))
                    t_vec = batch["text_emb"].to(device, dtype=torch.float32, non_blocking=use_amp)
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        logits, bottleneck = forward_segresnet_with_bottleneck(m_loc, x)
                        seg_loss = crit_seg(logits, y)
                        vlm_loss = 1.0 - F.cosine_similarity(adapter(bottleneck).float(), t_vec, dim=1, eps=1e-12).mean()
                        loss = seg_loss + VLM_LAMBDA * vlm_loss
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()

            local_models.append({k: v.detach().to("cpu", copy=True) for k, v in m_loc.state_dict().items()})
            weights.append(len(mapping[cid]))


            if use_amp:
                torch.cuda.empty_cache()

        global_model.load_state_dict(weighted_fedavg(local_models, weights))
        agg_sd = weighted_fedavg(local_models, weights)
        global_model.load_state_dict(agg_sd)
        val_sum = evaluate_global(global_model, env["val_fast_loader"], device, compute_hd95=False)
        cur_md = (val_sum["whole"][0] + val_sum["core"][0] + val_sum["enh"][0]) / 3.0

        torch.save(agg_sd, models_dir / f"global_round_{rnd}.pth")
        if cur_md > best_mean_dice:
            best_mean_dice = cur_md
            torch.save(agg_sd, models_dir / "best_global_model.pth")

        logs.append({
            "round": rnd,
            "selected": [str(c) for c in selected],
            "stable_rank": sr_123_r,
            "cond_num": cond_123_r,
            "val": val_sum,
            "mean_dice": round(cur_md, 4),
            "best_mean_dice": round(best_mean_dice, 4),
            "time_s": round(time.time() - t0, 2),
        })
        log_path.write_text(json.dumps(logs, indent=2))
        print(f"[A13 Frozen Seed={SEED}] Round {rnd+1:02d}/{ROUNDS} | Fast38={cur_md:.4f} (Best={best_mean_dice:.4f})")


    df_s123, _ = save_final_evaluation_and_comparisons("A13_frozen_seed123", out_dir, global_model, env, device)
    a3_s42_csv = env["exp_dir"] / "A3" / "final_per_case_metrics_frozen.csv"
    if a3_s42_csv.exists():
        subregions = [("WT", "Dice_Whole"), ("TC", "Dice_Core"), ("ET", "Dice_Enh"), ("Mean", "Dice_Mean")]
        dice_cols = [col for _, col in subregions]
        s42_means = pd.read_csv(a3_s42_csv, usecols=dice_cols).mean()
        s123_means = df_s123[dice_cols].mean()
        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        ms_rows = []
        for lbl, col in subregions:
            m42, m123 = float(s42_means[col]), float(s123_means[col])
            mean_2 = (m42 + m123) * 0.5
            sd_2 = abs(m42 - m123) * inv_sqrt2
            ms_rows.append({
                "Subregion": lbl,
                "Seed42_Mean": round(m42, 4),
                "Seed123_Mean": round(m123, 4),
                "CrossSeed_Mean_SD": f"{mean_2:.4f} ± {sd_2:.4f}",
            })
        pd.DataFrame(ms_rows).to_csv(out_dir / "A13_frozen_multiseed_summary.csv", index=False)



if __name__ == "__main__":
    if "--self-check" in sys.argv:
        set_all_seeds(SEED)
        ad = VLMAdapter(128, 512).requires_grad_(False)
        assert sum(p.numel() for p in ad.parameters() if p.requires_grad) == 0
        print("[Self-Check OK] A13 Frozen Seed=123 trainable adapter params = 0")
    else:
        main()

