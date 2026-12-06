# src/eval_metrics.py
from typing import Iterable, Tuple, Union

import numpy as np
import torch
from monai.metrics import compute_hausdorff_distance

ArrayLike = Union[np.ndarray, torch.Tensor]
ClassSpec = Union[int, np.integer, Iterable[int]]

EMPTY_MASK_HD95_PENALTY = 373.13


def _to_numpy(arr: ArrayLike) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        return arr.detach().cpu().numpy()
    return np.asarray(arr)


def _mask_for_classes(arr: np.ndarray, class_id: ClassSpec) -> np.ndarray:
    if isinstance(class_id, (int, np.integer)):
        return arr == class_id
    ids = tuple(class_id)
    if not ids:
        raise ValueError("class_id iterable must not be empty.")
    mask = arr == ids[0]
    for cid in ids[1:]:
        mask |= arr == cid
    return mask


def _extract_binary_masks(
    pred: ArrayLike,
    target: ArrayLike,
    class_id: ClassSpec,
) -> Tuple[np.ndarray, np.ndarray]:
    p_arr = _to_numpy(pred)
    t_arr = _to_numpy(target)
    if p_arr.shape != t_arr.shape:
        raise ValueError(f"Shape mismatch: pred {p_arr.shape} vs target {t_arr.shape}.")
    return _mask_for_classes(p_arr, class_id), _mask_for_classes(t_arr, class_id)


def _dice_from_masks(p_mask: np.ndarray, t_mask: np.ndarray) -> float:
    denom = int(np.count_nonzero(p_mask)) + int(np.count_nonzero(t_mask))
    if denom == 0:
        return 1.0
    inter = int(np.count_nonzero(p_mask & t_mask))
    return 2.0 * inter / denom


def _hd95_from_masks(
    p_mask: np.ndarray,
    t_mask: np.ndarray,
    percentile: float = 95.0,
    penalty: float = EMPTY_MASK_HD95_PENALTY,
) -> float:
    p_any = bool(np.any(p_mask))
    t_any = bool(np.any(t_mask))
    if not p_any and not t_any:
        return 0.0
    if not p_any or not t_any:
        return float(penalty)  # Max distance penalty when one mask is empty

    with torch.no_grad():
        p_tensor = torch.from_numpy(np.ascontiguousarray(p_mask)).unsqueeze(0).unsqueeze(0).float()
        t_tensor = torch.from_numpy(np.ascontiguousarray(t_mask)).unsqueeze(0).unsqueeze(0).float()
        hd = compute_hausdorff_distance(
            p_tensor, t_tensor, include_background=True, percentile=percentile
        )
    return float(hd.item())


def dice_score(pred: ArrayLike, target: ArrayLike, class_id: ClassSpec) -> float:
    """Compute binary Dice Similarity Coefficient for a class ID or group of class IDs."""
    p_mask, t_mask = _extract_binary_masks(pred, target, class_id)
    return _dice_from_masks(p_mask, t_mask)


def hausdorff95(
    pred: ArrayLike,
    target: ArrayLike,
    class_id: ClassSpec,
    percentile: float = 95.0,
    penalty: float = EMPTY_MASK_HD95_PENALTY,
) -> float:
    """Compute 95th-percentile Hausdorff distance for a class ID or group of class IDs."""
    p_mask, t_mask = _extract_binary_masks(pred, target, class_id)
    return _hd95_from_masks(p_mask, t_mask, percentile=percentile, penalty=penalty)