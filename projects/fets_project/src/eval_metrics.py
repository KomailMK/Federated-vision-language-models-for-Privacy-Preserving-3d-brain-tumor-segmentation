# src/eval_metrics.py
import numpy as np
import torch
from monai.metrics import compute_hausdorff_distance

EMPTY_MASK_HD95_PENALTY = 373.13


def dice_score(pred, target, class_id):
    p = pred == class_id
    t = target == class_id
    denom = int(np.count_nonzero(p)) + int(np.count_nonzero(t))
    if denom == 0:
        return 1.0
    inter = int(np.count_nonzero(p & t))
    return 2.0 * inter / denom


def hausdorff95(pred, target, class_id):
    p = pred == class_id
    t = target == class_id
    p_any = bool(np.any(p))
    t_any = bool(np.any(t))
    if not p_any and not t_any:
        return 0.0
    if not p_any or not t_any:
        return EMPTY_MASK_HD95_PENALTY  # Max distance penalty when one mask is empty

    with torch.no_grad():
        p_tensor = torch.from_numpy(np.ascontiguousarray(p)).unsqueeze(0).unsqueeze(0).float()
        t_tensor = torch.from_numpy(np.ascontiguousarray(t)).unsqueeze(0).unsqueeze(0).float()
        hd = compute_hausdorff_distance(p_tensor, t_tensor, include_background=True, percentile=95)
    return float(hd.item())