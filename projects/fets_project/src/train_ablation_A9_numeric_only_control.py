import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from monai.losses import DiceCELoss
from src.dataset import BraTSPreprocDataset
from src.round2_fl_common import (
    evaluate_global, format_target_mask, forward_segresnet_with_bottleneck,
    load_fets_env, make_segresnet, save_final_evaluation_and_comparisons,
    set_all_seeds, weighted_fedavg,
)

ROUNDS = 50
CLIENTS_PER_ROUND = 6
LOCAL_EPOCHS = 2
LR = 1e-4
AUX_LAMBDA = 0.1
NUMERIC_DIM = 7
SEED = 42


class NumericMorphologyHead(nn.Module):
    def __init__(self, in_channels=128, hidden_dim=512, out_dim=NUMERIC_DIM):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_channels, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, z):
        return self.fc(self.pool(z))


def extract_standardized_numeric_targets(preproc_dir: Path, cache_path: Path):
    if cache_path.exists():
        with open(cache_path, "r") as f:
            return json.load(f)
    keys, rows = [], []
    for npz_p in sorted(preproc_dir.glob("*.npz")):
        with np.load(npz_p) as data:
            seg = data["seg"]
        nz = np.nonzero(seg > 0)
        n_wt = nz[0].size
        if n_wt > 0:
            fg = seg[nz]
            v_wt = n_wt / 1000.0
            v_et = float(np.count_nonzero((fg == 3) | (fg == 4))) / 1000.0
            v_tc = float(np.count_nonzero(fg == 1)) / 1000.0 + v_et
            v_ed = float(np.count_nonzero(fg == 2)) / 1000.0
            com0, com1, com2 = float(nz[0].mean()), float(nz[1].mean()), float(nz[2].mean())
        else:
            v_wt = v_tc = v_et = v_ed = 0.0
            com0 = com1 = com2 = 64.0
        keys.append(npz_p.stem)
        rows.append((v_wt, v_tc, v_et, v_ed, com0, com1, com2))
    mat = np.asarray(rows, dtype=np.float32)
    mat_std = (mat - mat.mean(axis=0, keepdims=True)) / (mat.std(axis=0, keepdims=True) + 1e-6)
    out = {k: mat_std[i].tolist() for i, k in enumerate(keys)}
    with open(cache_path, "w") as f:
        json.dump(out, f)
    return out


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"
    set_all_seeds(SEED)

    out_dir = PROJECT_ROOT / "experiments" / "A9"
    (out_dir / "models").mkdir(parents=True, exist_ok=True)
    num_targets = extract_standardized_numeric_targets(PROJECT_ROOT / "data_preproc", out_dir / "A9_numeric_targets_7d.json")
    env = load_fets_env(proj_dim=NUMERIC_DIM, custom_emb_dict=num_targets)

        global_model = make_segresnet(device)
    num_head = NumericMorphologyHead().to(device)
    m_loc = make_segresnet(device)
    h_loc = NumericMorphologyHead().to(device)
    loc_params = list(m_loc.parameters()) + list(h_loc.parameters())
    crit_seg = DiceCELoss(to_onehot_y=True, softmax=True, squared_pred=True)

    client_ids = list(env["mapping"].keys())
    preproc_str = str(env["preproc_dir"])
    client_loaders = {
        cid: DataLoader(
            BraTSPreprocDataset(env["mapping"][cid], preproc_str, env["emb_map"]),
            batch_size=1, shuffle=True, pin_memory=use_amp,
        )
        for cid in client_ids
    }
    best_mean_dice = -1.0
    logs = []


    for rnd in range(ROUNDS):
        selected = random.sample(client_ids, min(CLIENTS_PER_ROUND, len(client_ids)))
        local_models, local_heads, weights = [], [], []
        global_sd = global_model.state_dict()
        head_sd = num_head.state_dict()
        t0 = time.time()

        for cid in selected:
            m_loc.load_state_dict(global_sd)
            h_loc.load_state_dict(head_sd)
            m_loc.train(); h_loc.train()
            opt = optim.AdamW(loc_params, lr=LR, weight_decay=1e-5)
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp, init_scale=8192.0)
            loader = DataLoader(BraTSPreprocDataset(env["mapping"][cid], str(env["preproc_dir"]), env["emb_map"]), batch_size=1, shuffle=True)

            loader = client_loaders[cid]

            for _ in range(LOCAL_EPOCHS):
                for batch in loader:
                    x = batch["image"].to(device, dtype=torch.float32, non_blocking=use_amp)
                    y = format_target_mask(batch["seg"].to(device, non_blocking=use_amp))
                    target_num = batch["text_emb"].to(device, dtype=torch.float32, non_blocking=use_amp)
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        logits, bottleneck = forward_segresnet_with_bottleneck(m_loc, x)
                        seg_loss = crit_seg(logits, y)
                        pred_num = h_loc(bottleneck).float()
                        aux_loss = F.smooth_l1_loss(pred_num, target_num) + (
                            1.0 - F.cosine_similarity(pred_num, target_num, dim=1, eps=1e-12).mean()
                        ) * 0.5
                        loss = seg_loss + AUX_LAMBDA * aux_loss
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()


            local_models.append({k: v.detach().to("cpu", copy=True) for k, v in m_loc.state_dict().items()})
            local_heads.append({k: v.detach().to("cpu", copy=True) for k, v in h_loc.state_dict().items()})
            weights.append(len(env["mapping"][cid]))

        global_model.load_state_dict(weighted_fedavg(local_models, weights))
        num_head.load_state_dict(weighted_fedavg(local_heads, weights))

        val_sum = evaluate_global(global_model, env["val_fast_loader"], device, compute_hd95=False)
        cur_md = float((val_sum["whole"][0] + val_sum["core"][0] + val_sum["enh"][0]) / 3.0)
        new_global_sd = global_model.state_dict()
        torch.save(new_global_sd, out_dir / "models" / f"global_round_{rnd}.pth")
        if cur_md > best_mean_dice:
            best_mean_dice = cur_md
            torch.save(new_global_sd, out_dir / "models" / "best_global_model.pth")
            torch.save(num_head.state_dict(), out_dir / "models" / "best_numeric_head.pth")

        logs.append({"round": rnd, "selected": [str(c) for c in selected], "val": val_sum, "mean_dice": round(cur_md, 4), "best_mean_dice": round(best_mean_dice, 4), "time_s": round(time.time() - t0, 2)})
        with open(out_dir / "train_logs_numeric.json", "w") as f:
            json.dump(logs, f, indent=2)
        print(f"[A9 Numeric-NoCLIP] Round {rnd+1:02d}/{ROUNDS} | Fast38 Mean={cur_md:.4f} (Best={best_mean_dice:.4f})")

    save_final_evaluation_and_comparisons("A9_numeric", out_dir, global_model, env, device)


if __name__ == "__main__":
    if "--self-check" in sys.argv:
        h = NumericMorphologyHead()
        out = h(torch.randn(2, 128, 16, 16, 16))
        assert out.shape == (2, 7), f"Unexpected shape: {out.shape}"
        print("[Self-Check OK] A9 NumericMorphologyHead output shape:", out.shape)
    else:
        main()
