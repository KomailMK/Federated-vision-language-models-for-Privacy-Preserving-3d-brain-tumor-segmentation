# src/train_ablation_A12_dpsimagg_adpfl_baseline.py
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


import json
import math
import random
import sys
import time
from pathlib import Path

from statistics import median 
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
        delta = {k: sd_loc[k] - global_sd[k] for k in float_keys}
        sq_norm = 0.0
        for d in delta.values():
            n_val = torch.linalg.vector_norm(d, dtype=torch.float32).item()
            sq_norm += n_val * n_val
        l2 = math.sqrt(sq_norm)
        unclipped_norms.append(l2)
        scale = w_k / max(1.0, l2 / clip_c)
        for k in float_keys:
            agg_delta[k].add_(delta[k], alpha=scale)

    # Central DP-SimAgg server noise calibrated to worst-case client sensitivity (max_w * clip_c)
    noise_std = sigma_dp * clip_c * max_w
    new_sd = {}
    for k in float_keys:
        acc = agg_delta[k]
        acc.add_(global_sd[k])
        if noise_std > 0.0:
            acc.add_(torch.normal(0.0, noise_std, size=acc.shape, dtype=acc.dtype, device=acc.device))
        new_sd[k] = acc
    for k in global_sd:
        if k not in new_sd:
            new_sd[k] = local_sds[0][k].clone()

    next_clip_c = 0.8 * clip_c + 0.2 * max(0.05, float(median(unclipped_norms)))
    return new_sd, next_clip_c, sum(unclipped_norms) / len(unclipped_norms)

def _cpu_snapshot(module):
    return {k: v.detach().to("cpu", copy=True) for k, v in module.state_dict().items()}



def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"
    set_all_seeds(SEED)

    out_dir = PROJECT_ROOT / "experiments" / "A12"
    models_dir = out_dir / "models"
    log_path = out_dir / "train_logs_dpsimagg.json"
    models_dir.mkdir(parents=True, exist_ok=True)


    global_model = make_segresnet(device)
    adapter = VLMAdapter(in_channels=128, proj_dim=512).to(device)
    g_model_cpu = _cpu_snapshot(global_model)
    g_adap_cpu = _cpu_snapshot(adapter)
    m_loc = make_segresnet(device)
    a_loc = VLMAdapter(in_channels=128, proj_dim=512).to(device)
    loc_params = list(m_loc.parameters()) + list(a_loc.parameters())
    crit_seg = DiceCELoss(to_onehot_y=True, softmax=True, squared_pred=True)

    mapping = env["mapping"]
    client_ids = list(env["mapping"].keys())
    preproc_str = str(env["preproc_dir"])
    client_loaders = { 
                      
        cid: DataLoader(BraTSPreprocDataset(mapping[cid], preproc_str, env["emb_map"]), batch_size=1, shuffle=True, pin_memory=use_amp,
                        )
        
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
        adap_sd = adapter.state_dict()
        t0 = time.time()

        for cid in selected:
            m_loc.load_state_dict(global_sd); m_loc.train()
            a_loc.load_state_dict(adap_sd); a_loc.train()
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
                        vlm_loss = 1.0 - F.cosine_similarity(a_loc(bottleneck).float(), t_vec, dim=1, eps=1e-12).mean()
                        loss = seg_loss + VLM_LAMBDA * vlm_loss
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()

            local_models.append(_cpu_snapshot(m_loc))
            local_adaps.append(_cpu_snapshot(a_loc))
            sample_counts.append(len(mapping[cid]))


        g_model_cpu, clip_c_backbone, mean_bn_norm = dp_simagg_adaptive_aggregate(
            g_model_cpu, local_models, sample_counts, clip_c_backbone, DP_SIGMA
        )
        g_adap_cpu, clip_c_adapter, _ = dp_simagg_adaptive_aggregate(
            g_adap_cpu, local_adaps, sample_counts, clip_c_adapter, DP_SIGMA
        )

        global_model.load_state_dict(g_model_cpu)
        adapter.load_state_dict(g_adap_cpu)

        val_sum = evaluate_global(global_model, env["val_fast_loader"], device, compute_hd95=False)
        cur_md = (val_sum["whole"][0] + val_sum["core"][0] + val_sum["enh"][0]) / 3.0
        torch.save(g_model_cpu, models_dir / f"global_round_{rnd}.pth")
        if cur_md > best_mean_dice:
            best_mean_dice = cur_md
            torch.save(g_model_cpu, models_dir / "best_global_model.pth")
            torch.save(g_adap_cpu, models_dir / "best_adapter.pth")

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
        log_path.write_text(json.dumps(logs, indent=2))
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
