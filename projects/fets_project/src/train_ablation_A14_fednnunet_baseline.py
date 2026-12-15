# src/train_ablation_A14_fednnunet_baseline.py
"""
Ablation A14: Like-for-Like Federated 3D nnU-Net (MONAI DynUNet / FednnU-Net) Baseline
Addresses Round-2 Reviewer Weakness 5 & Related Work (nnU-Net / FednnU-Net):
- Trains MONAI's official 3D nnU-Net architecture (DynUNet with 5 resolution stages
  128^3 -> 64^3 -> 32^3 -> 16^3 -> 8^3, instance normalization, and LeakyReLU) under the
  exact same 23-institution 80/20 FeTS 2022 split (N_train=1,005, N_val=246), m=6 client
  subsampling, AdamW/DiceCELoss, and 50-round federated protocol!
- Logs parameter footprint, per-round MB bandwidth, and paired N=246 Wilcoxon comparisons
  against both Vision SegResNet Baseline and Flagship DP-Fed-VLM to experiments/A14/.
"""

import copy
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from monai.losses import DiceCELoss
from monai.networks.nets import DynUNet
from src.dataset import BraTSPreprocDataset
from src.round2_fl_common import (
    evaluate_global, format_target_mask, load_fets_env,
    save_final_evaluation_and_comparisons, set_all_seeds, weighted_fedavg,
)

ROUNDS = 50
CLIENTS_PER_ROUND = 6
LOCAL_EPOCHS = 2
LR = 1e-4
SEED = 42


def make_3d_nnunet(device):
    kernels = [[3, 3, 3]] * 5
    strides = [[1, 1, 1], [2, 2, 2], [2, 2, 2], [2, 2, 2], [2, 2, 2]]
    return DynUNet(
        spatial_dims=3,
        in_channels=4,
        out_channels=4,
        kernel_size=kernels,
        strides=strides,
        upsample_kernel_size=strides[1:],
        norm_name="INSTANCE",
        deep_supervision=False,
        res_block=True,
    ).to(device)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"
    set_all_seeds(SEED)

    out_dir = PROJECT_ROOT / "experiments" / "A14"
    (out_dir / "models").mkdir(parents=True, exist_ok=True)
    env = load_fets_env(proj_dim=512)

    global_model = make_3d_nnunet(device)
    m_loc = copy.deepcopy(global_model)
    loc_params = list(m_loc.parameters())
    n_params = sum(p.numel() for p in global_model.parameters())
    mb_fp32 = n_params * 4 / 1e6
    print(f"[A14 FednnU-Net (DynUNet)] Params: {n_params:,} ({mb_fp32:.2f} MB/direction, {mb_fp32*2:.2f} MB bidirectional/client)")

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
        total_samples = float(sum(len(mapping[cid]) for cid in selected))
        agg_sd = None
        global_sd = global_model.state_dict()
        t0 = time.time()

        for cid in selected:
            m_loc.load_state_dict(global_sd)
            m_loc.train()
            opt = optim.AdamW(loc_params, lr=LR, weight_decay=1e-5)
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp, init_scale=8192.0)
            loader = DataLoader(BraTSPreprocDataset(mapping[cid], str(env["preproc_dir"]), env["emb_map"]), batch_size=1, shuffle=True)

            for _ in range(LOCAL_EPOCHS):
                for batch in client_loaders[cid]:
                    x = batch["image"].to(device, dtype=torch.float32, non_blocking=use_amp)
                    y = format_target_mask(batch["seg"].to(device, non_blocking=use_amp))
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        logits = m_loc(x)
                        loss = crit_seg(logits, y)
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()


            w_k = len(mapping[cid]) / total_samples
            with torch.no_grad():
                if agg_sd is None:
                    agg_sd = {
                        k: (v.detach().to("cpu", copy=True).mul_(w_k) if v.is_floating_point() else v.detach().to("cpu", copy=True))
                        for k, v in m_loc.state_dict().items()
                    }
                else:
                    for k, v in m_loc.state_dict().items():
                        if v.is_floating_point():
                            agg_sd[k].add_(v.detach().to("cpu"), alpha=w_k)

        global_model.load_state_dict(agg_sd)

        global_model.load_state_dict(weighted_fedavg(local_models, weights))
        val_sum = evaluate_global(global_model, env["val_fast_loader"], device, compute_hd95=False)
        cur_md = float(np.mean([val_sum["whole"][0], val_sum["core"][0], val_sum["enh"][0]]))
        torch.save(global_model.state_dict(), out_dir / "models" / f"global_round_{rnd}.pth")
        if cur_md > best_mean_dice:
            best_mean_dice = cur_md
            torch.save(global_model.state_dict(), out_dir / "models" / "best_global_model.pth")

        logs.append({"round": rnd, "selected": [str(c) for c in selected], "params": n_params, "mb_fp32": round(mb_fp32, 2), "val": val_sum, "mean_dice": round(cur_md, 4), "best_mean_dice": round(best_mean_dice, 4), "time_s": round(time.time() - t0, 2)})
        with open(out_dir / "train_logs_fednnunet.json", "w") as f:
            json.dump(logs, f, indent=2)
        print(f"[A14 FednnU-Net] Round {rnd+1:02d}/{ROUNDS} | Fast38={cur_md:.4f} (Best={best_mean_dice:.4f})")

    save_final_evaluation_and_comparisons("A14_fednnunet", out_dir, global_model, env, device)


if __name__ == "__main__":
    if "--self-check" in sys.argv:
        net = make_3d_nnunet("cpu")
        n_p = sum(p.numel() for p in net.parameters())
        assert n_p > 1_000_000
        print(f"[Self-Check OK] A14 DynUNet (FednnU-Net) params = {n_p:,} ({n_p*4/1e6:.2f} MB)")
    else:
        main()
