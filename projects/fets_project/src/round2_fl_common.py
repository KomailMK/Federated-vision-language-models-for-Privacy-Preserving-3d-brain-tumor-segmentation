# src/round2_fl_common.py
"""
Shared Federated Learning harness for Round-2 GPU Ablations (A9-A14).
Reuses the exact FeTS 2022 80/20 client-stratified split (N_train=1,005, N_val=246, N_fast=38),
deterministic MONAI .npz loader, mixed-precision AMP setup, and paired Wilcoxon + 95% CI evaluator
so every new ablation (A9-A14) is strictly like-for-like against Vision Baseline, A2, A3, and A5.
"""

import json
import random
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from scipy.stats import wilcoxon

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from monai.networks.nets import SegResNet
from src.dataset import BraTSPreprocDataset
from src.eval_metrics import dice_score, hausdorff95


def _normalize_stem(key_str: str) -> str:
    base = key_str.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    dot = base.rfind(".")
    stem = base[:dot] if dot > 0 else base
    return stem.replace(".nii", "")


class SafeEmbDict(dict):
    def __init__(self, initial_data=None, dim=512):
        super().__init__()
        self.default_vec = [0.0] * dim
        if isinstance(initial_data, dict):
            for k, v in initial_data.items():
                vec = v.get("embedding", v.get("text_emb", v)) if isinstance(v, dict) else v
                ks = str(k).strip()
                self[ks] = vec
                self[_normalize_stem(ks)] = vec

    def __getitem__(self, key):
        ks = str(key).strip()
        val = self.get(ks)
        if val is not None:
            return val
        val = self.get(_normalize_stem(ks))
        return val if val is not None else self.default_vec



def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_fets_env(proj_dim=512, custom_emb_dict=None):
    src_dir = PROJECT_ROOT / "src"
    preproc_dir = PROJECT_ROOT / "data_preproc"
    exp_dir = PROJECT_ROOT / "experiments"

    with open(exp_dir / "train_val_split.json", "r") as f:
        sp = json.load(f)

    if custom_emb_dict is not None:
        emb_map = SafeEmbDict(custom_emb_dict, dim=proj_dim)
    else:
        with open(src_dir / "text_embeddings.json", "r", encoding="utf-8") as f:
            emb_map = SafeEmbDict(json.load(f), dim=proj_dim)

    pin_mem = torch.cuda.is_available()
    val_fast_loader = DataLoader(
        BraTSPreprocDataset(sp["val_cases_fast"], str(preproc_dir), emb_map),
        batch_size=1, shuffle=False, num_workers=0, pin_memory=pin_mem,
    )
    val_full_loader = DataLoader(
        BraTSPreprocDataset(sp["val_cases_full"], str(preproc_dir), emb_map),
        batch_size=1, shuffle=False, num_workers=0, pin_memory=pin_mem,
    )
    return {
        "preproc_dir": preproc_dir,
        "exp_dir": exp_dir,
        "mapping": sp["train_mapping"],
        "val_cases_fast": sp["val_cases_fast"],
        "val_cases_full": sp["val_cases_full"],
        "case_to_client": sp["case_to_client"],
        "emb_map": emb_map,
        "val_fast_loader": val_fast_loader,
        "val_full_loader": val_full_loader,
    }


def make_segresnet(device):
    return SegResNet(
        spatial_dims=3, init_filters=16, in_channels=4, out_channels=4,
        dropout_prob=0.2, blocks_down=(1, 2, 2, 4), blocks_up=(1, 1, 1),
    ).to(device)


def forward_segresnet_with_bottleneck(model, x):
    bottleneck, down_x = model.encode(x)
    down_x.reverse()
    return model.decode(bottleneck, down_x), bottleneck


def format_target_mask(y):
    y = y.to(dtype=torch.long)
    y[y == 4] = 3
    y.clamp_(min=0, max=3)
    if y.ndim == 4:
        y = y.unsqueeze(1)
    return y


@torch.no_grad()
def weighted_fedavg(state_dicts, weights):
    total = float(sum(weights))
    norm_weights = [w / total for w in weights]
    first = state_dicts[0]
    agg = {}
    for k, v0 in first.items():
        if v0.is_floating_point():
            acc = v0.mul(norm_weights[0])
            for i in range(1, len(state_dicts)):
                acc.add_(state_dicts[i][k], alpha=norm_weights[i])
            agg[k] = acc
        else:
            agg[k] = v0.clone()
    return agg



@torch.inference_mode()
def evaluate_global(model, loader, device, compute_hd95=False, case_list=None):
    model.eval()
    non_blocking = str(device).startswith("cuda")
    dices = {"whole": [], "core": [], "enh": []}
    hd95s = {"whole": [], "core": [], "enh": []} if compute_hd95 else None
    per_case_records = [] if compute_hd95 else None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for idx, batch in enumerate(loader):
            x = batch["image"].to(device, dtype=torch.float32, non_blocking=non_blocking)
            pred = model(x).argmax(dim=1).cpu().numpy()[0]
            gt = batch["seg"][0].to(dtype=torch.long).numpy()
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


def save_final_evaluation_and_comparisons(tag, out_dir, model, env, device):
    """Evaluates best_global_model.pth on all 246 unseen cases and compares against Vision Baseline, A2, A3, and DP-A5."""
    best_ckpt = out_dir / "models" / "best_global_model.pth"
    model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))
    final_dice, final_hd95, per_case_list = evaluate_global(
        model, env["val_full_loader"], device, compute_hd95=True, case_list=env["val_cases_full"]
    )
    case_to_client = env["case_to_client"]
    for row in per_case_list:
        row["Partition_ID"] = str(case_to_client.get(row["Subject_ID"], "Unknown"))

    df_new = pd.DataFrame(per_case_list).sort_values("Subject_ID").reset_index(drop=True)
    df_new.to_csv(out_dir / f"final_per_case_metrics_{tag}.csv", index=False)

    pd.DataFrame([
        {
            "Region": reg.capitalize(),
            "Dice_Mean_SD": f"{final_dice[reg][0]:.4f} ± {final_dice[reg][1]:.4f}",
            "HD95_Mean_SD": f"{final_hd95[f'hd95_{reg}'][0]:.2f} ± {final_hd95[f'hd95_{reg}'][1]:.2f}",
        }
        for reg in ["whole", "core", "enh"]
    ]).to_csv(out_dir / f"final_paper_summary_{tag}.csv", index=False)

    subregions = [("WT", "Dice_Whole"), ("TC", "Dice_Core"), ("ET", "Dice_Enh"), ("Mean", "Dice_Mean")]
    use_cols = ["Subject_ID"] + [col for _, col in subregions]
    new_stats = {
        col: (df_new[col].to_numpy(), f"{df_new[col].mean():.4f} ± {df_new[col].std():.4f}")
        for _, col in subregions
    }

    refs = [
        ("VisBase_L0", env["exp_dir"] / "run_lambda_0.0_ep_2" / "final_per_case_metrics.csv"),
        ("Trainable_A2", env["exp_dir"] / "run_lambda_0.1_ep_2" / "final_per_case_metrics.csv"),
        ("Frozen_A3", env["exp_dir"] / "A3" / "final_per_case_metrics_frozen.csv"),
        ("DP_FedVLM_A5", env["exp_dir"] / "A5" / "final_per_case_metrics_dp.csv"),
    ]
    comp_rows = []
    for ref_name, ref_csv in refs:
        if not ref_csv.exists():
            continue
        df_ref = pd.read_csv(ref_csv, usecols=use_cols).sort_values("Subject_ID").reset_index(drop=True)
        for reg_lbl, col in subregions:
            new_vals, new_summary = new_stats[col]
            ref_vals = df_ref[col].to_numpy()
            _, p_val = wilcoxon(ref_vals, new_vals)
            comp_rows.append({
                "Comparison": f"{tag} vs {ref_name}",
                "Subregion": reg_lbl,
                "New_Dice_Mean_SD": new_summary,
                "Ref_Dice_Mean_SD": f"{df_ref[col].mean():.4f} ± {df_ref[col].std():.4f}",
                "Paired_Delta": f"{np.mean(new_vals - ref_vals):+.4f}",
                "Wilcoxon_p": round(float(p_val), 6),
            })
    df_comp = pd.DataFrame(comp_rows)
    df_comp.to_csv(out_dir / f"{tag}_comparison_summary.csv", index=False)
    print(f"\n=== [{tag}] FINAL N=246 PAIRED COMPARISON SUMMARY ===")
    print(df_comp.to_string(index=False))
    return df_new, df_comp
