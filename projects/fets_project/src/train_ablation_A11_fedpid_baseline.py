import json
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
    set_all_seeds, weighted_fedavg,
)

ROUNDS = 50
CLIENTS_PER_ROUND = 6
LOCAL_EPOCHS = 2
LR = 1e-4
SEED = 42
KP, KI, KD = 1.0, 0.10, 0.05  # PID gains for client loss-drift weighting


def _parse_vlm_lambda(argv):
    for i, arg in enumerate(argv):
        if arg.startswith("--lambda_vlm="):
            return float(arg.split("=", 1)[1])
        if arg == "--lambda_vlm" and i + 1 < len(argv):
            return float(argv[i + 1])
    return 0.0


class FedPIDController:
    """Computes PID-modulated aggregation weights from per-client training loss trajectories."""
    def __init__(self, client_ids, kp=KP, ki=KI, kd=KD):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.integral = {str(c): 0.0 for c in client_ids}
        self.prev_loss = {str(c): None for c in client_ids}

    def compute_weights(self, selected_cids, sample_counts, client_losses):
        inv_mean_l = 1.0 / (sum(client_losses) / len(client_losses) + 1e-8)
        kp, ki, kd = self.kp, self.ki, self.kd
        integral = self.integral
        prev_loss = self.prev_loss
        pid_scores = []
        for cid, n_k, l_k in zip(selected_cids, sample_counts, client_losses):
            c_str = str(cid)
            err = l_k * inv_mean_l  # Normalized proportional cost
            integ = 0.8 * integral[c_str] + err
            integral[c_str] = integ
            prev = prev_loss[c_str]
            deriv = 0.0 if prev is None or prev <= l_k else (prev - l_k) * inv_mean_l
            prev_loss[c_str] = l_k
            # Combine sample share with PID cost-reduction score (upweights high-error long-tail sites safely)
            u_k = max(0.1, kp * err + ki * integ + kd * deriv)
            pid_scores.append(float(n_k) * u_k)
        inv_total = 1.0 / sum(pid_scores)
        return [s * inv_total for s in pid_scores]



def main():
    vlm_lambda = _parse_vlm_lambda(sys.argv[1:])    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"
    set_all_seeds(SEED)

    sub_tag = "A11_fedpid_vlm" if vlm_lambda > 0 else "A11_fedpid"
    out_dir = PROJECT_ROOT / "experiments" / ("A11_vlm" if vlm_lambda > 0 else "A11")
    (out_dir / "models").mkdir(parents=True, exist_ok=True)
    env = load_fets_env(proj_dim=512)

    global_model = make_segresnet(device)
    adapter = VLMAdapter(in_channels=128, proj_dim=512).to(device) if vlm_lambda > 0 else None
    m_loc = make_segresnet(device)
    a_loc = VLMAdapter(in_channels=128, proj_dim=512).to(device) if adapter is not None else None
    loc_params = list(m_loc.parameters()) + (list(a_loc.parameters()) if a_loc is not None else [])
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
    pid = FedPIDController(client_ids)
    best_mean_dice = -1.0
    logs = []


    for rnd in range(ROUNDS):
        selected = random.sample(client_ids, min(CLIENTS_PER_ROUND, len(client_ids)))
        local_models, local_adaps, sample_counts, client_losses = [], [], [], []
        global_sd = global_model.state_dict()
        adap_sd = adapter.state_dict() if adapter is not None else None
        t0 = time.time()

        for cid in selected:
            m_loc.load_state_dict(global_sd)
            m_loc.train()
            if a_loc is not None:
                a_loc.load_state_dict(adap_sd)
                a_loc.train()
            opt = optim.AdamW(loc_params, lr=LR, weight_decay=1e-5)
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp, init_scale=8192.0)
            loader = DataLoader(BraTSPreprocDataset(env["mapping"][cid], str(env["preproc_dir"]), env["emb_map"]), batch_size=1, shuffle=True)

            loader = client_loaders[cid]

            ep_loss_sum = torch.zeros((), device=device, dtype=torch.float32)
            n_steps = 0
            for _ in range(LOCAL_EPOCHS):
                for batch in loader:
                    x = batch["image"].to(device, dtype=torch.float32, non_blocking=use_amp)
                    y = format_target_mask(batch["seg"].to(device, non_blocking=use_amp))
                    t_vec = (
                        batch["text_emb"].to(device, dtype=torch.float32, non_blocking=use_amp)
                        if a_loc is not None
                        else None
                    )
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        if a_loc is not None:
                            logits, bottleneck = forward_segresnet_with_bottleneck(m_loc, x)
                            loss = crit_seg(logits, y) + vlm_lambda * (
                                1.0 - F.cosine_similarity(a_loc(bottleneck).float(), t_vec, dim=1, eps=1e-12).mean()
                            )
                        else:
                            loss = crit_seg(m_loc(x), y)
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                    ep_loss_sum += loss.detach()
                    n_steps += 1

            local_models.append({k: v.detach().to("cpu", copy=True) for k, v in m_loc.state_dict().items()})
            if a_loc is not None:
                local_adaps.append({k: v.detach().to("cpu", copy=True) for k, v in a_loc.state_dict().items()})
            sample_counts.append(len(env["mapping"][cid]))
            client_losses.append(ep_loss_sum.item() / max(1, n_steps))


        pid_weights = pid.compute_weights(selected, sample_counts, client_losses)
        global_model.load_state_dict(weighted_fedavg(local_models, pid_weights))
        if adapter is not None:
            adapter.load_state_dict(weighted_fedavg(local_adaps, pid_weights))

        val_sum = evaluate_global(global_model, env["val_fast_loader"], device, compute_hd95=False)
        cur_md = (val_sum["whole"][0] + val_sum["core"][0] + val_sum["enh"][0]) / 3.0

        new_global_sd = global_model.state_dict()
        torch.save(new_global_sd, out_dir / "models" / f"global_round_{rnd}.pth")
        if cur_md > best_mean_dice:
            best_mean_dice = cur_md
            torch.save(new_global_sd, out_dir / "models" / "best_global_model.pth")


        logs.append({"round": rnd, "selected": [str(c) for c in selected], "pid_weights": [round(w, 4) for w in pid_weights], "val": val_sum, "mean_dice": round(cur_md, 4), "best_mean_dice": round(best_mean_dice, 4), "time_s": round(time.time() - t0, 2)})
        with open(out_dir / "train_logs_fedpid.json", "w") as f:
            json.dump(logs, f, indent=2)
        print(f"[{sub_tag}] Round {rnd+1:02d}/{ROUNDS} | Fast38={cur_md:.4f} (Best={best_mean_dice:.4f})")

    save_final_evaluation_and_comparisons(sub_tag, out_dir, global_model, env, device)


if __name__ == "__main__":
    if "--self-check" in sys.argv:
        ctrl = FedPIDController(["1", "2", "3"])
        w = ctrl.compute_weights(["1", "2", "3"], [400, 10, 10], [0.25, 0.60, 0.55])
        assert abs(sum(w) - 1.0) < 1e-6 and all(x > 0 for x in w)
        print("[Self-Check OK] A11 FedPIDController weights:", [round(x, 4) for x in w])
    else:
        main()
