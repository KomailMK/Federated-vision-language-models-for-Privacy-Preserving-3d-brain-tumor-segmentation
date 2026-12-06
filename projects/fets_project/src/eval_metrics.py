# src/eval_metrics.py
import numpy as np
import torch
from monai.metrics import compute_hausdorff_distance

def dice_score(pred, target, class_id):
    p = (pred == class_id).astype(np.uint8)
    t = (target == class_id).astype(np.uint8)
    inter = (p & t).sum()
    denom = p.sum() + t.sum()
    if denom == 0:
        return 1.0
    return float(2.0 * inter / denom)

def hausdorff95(pred, target, class_id):
    p = (pred == class_id).astype(np.uint8)
    t = (target == class_id).astype(np.uint8)
    if p.sum() == 0 and t.sum() == 0:
        return 0.0
    if p.sum() == 0 or t.sum() == 0:
        return 373.13  # Max distance penalty when one mask is empty

    p_tensor = torch.from_numpy(p).unsqueeze(0).unsqueeze(0).float()
    t_tensor = torch.from_numpy(t).unsqueeze(0).unsqueeze(0).float()
    hd = compute_hausdorff_distance(p_tensor, t_tensor, include_background=True, percentile=95)
    return float(hd.item())