"""
Ablation A12: Whole-Model Central/Adaptive DP-FL Baseline (DP-SimAgg / ADP-FL)
Addresses Round-2 Reviewer Question 3, Weakness 1/4, & Related Work (DP-SimAgg / ADP-FL):
- Directly tests on FeTS 2022 what happens when adaptive L2 update clipping + server-side
  central Gaussian DP noise (DP-SimAgg / ADP-FL) is applied to the ENTIRE 4.71M-parameter
  3D SegResNet vision backbone (and adapter) vs. Fed-VLM's branch-selective adapter-only DP!
- Tracks exponential moving median of client backbone update norms (ADP-FL adaptive clipping C^(r))
  and adds central Gaussian noise N(0, (sigma_dp * C^(r) / m)^2 I) at the server aggregator.
- Saves checkpoints, logs, and paired N=246 Wilcoxon comparisons to experiments/A12/.
"""

import copy
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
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
    set_all_seeds,
)

ROUNDS = 50
CLIENTS_PER_ROUND = 6
LOCAL_EPOCHS = 2
LR = 1e-4
VLM_LAMBDA = 0.1
DP_SIGMA = 0.05
INIT_CLIP_C = 1.0
SEED = 42


@torch.no_grad()
def dp_simagg_adaptive_aggregate(global_sd, local_sds, sample_counts, clip_c, sigma_dp):
    """
    Central DP-SimAgg + ADP-FL adaptive clipping:
    1. Computes per-client update deltas Δw_k and L2 norms ||Δw_k||_2.
    2. Clips each Δw_k to adaptive ceiling C^(r), aggregates sample-proportionally,
       and injects central server-side Gaussian noise calibrated to max client weight * C^(r) * sigma_dp.
    3. Updates C^(r+1) via exponential moving median of observed unclipped norms.
    """
    float_keys = [k for k, v in global_sd.items() if v.is_floating_point()]
    total_samples = float(sum(sample_counts))
    weights = [n / total_samples for n in sample_counts]
    max_w = max(weights)

    agg_delta = {k: torch.zeros_like(global_sd[k]) for k in float_keys}
    unclipped_norms = []

    for sd_loc, w_k in zip(local_sds, weights):
        delta = {k: (sd_loc[k] - global_sd[k]) for k in float_keys}
        sq_sum = 0.0
        for d in delta.values():
            df = d.reshape(-1)
            if df.dtype != torch.float32:
                df = df.float()
            sq_sum += float(torch.dot(df, df).item())
        l2 = math.sqrt(sq_sum)
        unclipped_norms.append(l2)
        scale = w_k / max(1.0, l2 / clip_c)
        for k in float_keys:
            agg_delta[k].add_(delta[k], alpha=scale)

    # Central DP-SimAgg server noise calibrated to worst-case client sensitivity (max_w * clip_c)
    noise_std = sigma_dp * clip_c * max_w
    new_sd = {}
    for k, v in global_sd.items():
        if k in agg_delta:
            t = agg_delta[k]
            t.add_(v)
            if noise_std > 0.0:
                t.add_(torch.randn_like(t), alpha=noise_std)
            new_sd[k] = t
        else:
            new_sd[k] = local_sds[0][k].clone()

    next_clip_c = float(0.8 * clip_c + 0.2 * max(0.05, float(np.median(unclipped_norms))))
    return new_sd, next_clip_c, float(np.mean(unclipped_norms))


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"
    set_all_seeds(SEED)

    out_dir = PROJECT_ROOT / "experiments" / "A12"
    (out_dir / "models").mkdir(parents=True, exist_ok=True)
    env = load_fets_env(proj_dim=512)

    global_model = make_segresnet(device)
    adapter = VLMAdapter(in_channels=128, proj_dim=512).to(device)
    m_loc = copy.deepcopy(global_model)
    a_loc = copy.deepcopy(adapter)
    crit_seg = DiceCELoss(to_onehot_y=True, softmax=True, squared_pred=True)

    client_ids = list(env["mapping"].keys())
    client_datasets = {
        cid: BraTSPreprocDataset(env["mapping"][cid], str(env["preproc_dir"]), env["emb_map"])
        for cid in client_ids
    }
    clip_c_backbone = INIT_CLIP_C
    clip_c_adapter = INIT_CLIP_C
    best_mean_dice = -1.0
    logs = []

    for rnd in range(ROUNDS):
        selected = random.sample(client_ids, min(CLIENTS_PER_ROUND, len(client_ids)))
        local_models, local_adaps, sample_counts = [], [], []
        global_sd = global_model.state_dict()
        adapter_sd = adapter.state_dict()
        t0 = time.time()

        for cid in selected:
            m_loc.load_state_dict(global_sd)
            a_loc.load_state_dict(adapter_sd)
            m_loc.train()
            a_loc.train()
            opt = optim.AdamW(list(m_loc.parameters()) + list(a_loc.parameters()), lr=LR, weight_decay=1e-5)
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
                        v_img = a_loc(bottleneck).float()
                        loss = seg_loss + VLM_LAMBDA * (1.0 - F.cosine_similarity(v_img, t_vec, dim=1).mean())
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()

            local_models.append({k: v.detach().to("cpu", copy=True) for k, v in m_loc.state_dict().items()})
            local_adaps.append({k: v.detach().to("cpu", copy=True) for k, v in a_loc.state_dict().items()})
            sample_counts.append(len(env["mapping"][cid]))
            del opt

        g_model_cpu = {k: v.detach().to("cpu", copy=True) for k, v in global_sd.items()}
        g_adap_cpu = {k: v.detach().to("cpu", copy=True) for k, v in adapter_sd.items()}

        new_m_sd, clip_c_backbone, mean_bn_norm = dp_simagg_adaptive_aggregate(g_model_cpu, local_models, sample_counts, clip_c_backbone, DP_SIGMA)
        new_a_sd, clip_c_adapter, _ = dp_simagg_adaptive_aggregate(g_adap_cpu, local_adaps, sample_counts, clip_c_adapter, DP_SIGMA)

        global_model.load_state_dict(new_m_sd)
        adapter.load_state_dict(new_a_sd)

        val_sum = evaluate_global(global_model, env["val_fast_loader"], device, compute_hd95=False)
        cur_md = float(np.mean([val_sum["whole"][0], val_sum["core"][0], val_sum["enh"][0]]))
        torch.save(global_model.state_dict(), out_dir / "models" / f"global_round_{rnd}.pth")
        if cur_md > best_mean_dice:
            best_mean_dice = cur_md
            torch.save(global_model.state_dict(), out_dir / "models" / "best_global_model.pth")
            torch.save(adapter.state_dict(), out_dir / "models" / "best_adapter.pth")

        logs.append({
            "round": rnd,
            "selected": [str(c) for c in selected],
            "clip_c_backbone": round(clip_c_backbone, 4),
            "mean_backbone_norm": round(mean_bn_norm, 4),
            "val": val_sum,
            "mean_dice": round(cur_md, 4),
            "best_mean_dice": round(best_mean_dice, 4),
            "time_s": round(time.time() - t0, 2),
        })
        with open(out_dir / "train_logs_dpsimagg.json", "w") as f:
            json.dump(logs, f, indent=2)
        print(f"[A12 WholeModel-DPSimAgg/ADPFL] Round {rnd+1:02d}/{ROUNDS} | Fast38={cur_md:.4f} | C_bn={clip_c_backbone:.3f}")

    save_final_evaluation_and_comparisons("A12_dpsimagg", out_dir, global_model, env, device)


if __name__ == "__main__":
    if "--self-check" in sys.argv:
        g = {"w": torch.zeros(10), "step": torch.tensor(3)}
        locs = [{"w": torch.ones(10) * 2.0, "step": torch.tensor(4)}, {"w": torch.ones(10) * 0.5, "step": torch.tensor(4)}]
        out_sd, next_c, mn = dp_simagg_adaptive_aggregate(g, locs, [100, 20], 1.0, 0.05)
        assert out_sd["w"].shape == (10,) and next_c > 0
        print(f"[Self-Check OK] A12 dp_simagg_adaptive_aggregate next_c={next_c:.4f}, mean_norm={mn:.4f}")
    else:
        main()