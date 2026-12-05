import argparse
import os
import random
from pathlib import Path
from typing import Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from monai.networks.nets import SegResNet

# --- Configuration ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PREPROC_DIR = PROJECT_ROOT / "data_preproc"
MODEL_WEIGHTS = (
    PROJECT_ROOT / "experiments" / "run_lambda_0.1_ep_2" / "models" / "best_global_model.pth"
)
EVAL_DIR = PROJECT_ROOT / "Model Evaluation"

# RGBA colormap with embedded alpha avoids masked-array copies
BRATS_CMAP = ListedColormap([
    (0.0, 0.0, 0.0, 0.0),  # 0: Background (transparent)
    (1.0, 0.0, 0.0, 0.6),  # 1: Necrotic Core
    (0.0, 0.5, 0.0, 0.6),  # 2: Edema
    (0.0, 0.0, 0.0, 0.0),  # 3: Unused
    (1.0, 1.0, 0.0, 0.6),  # 4: Enhancing Tumor
])

LEGEND_ELEMENTS = [
    Patch(facecolor="red", label="Necrotic Core (1)"),
    Patch(facecolor="green", label="Edema (2)"),
    Patch(facecolor="yellow", label="Enhancing (4)"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize 3D SegResNet brain tumor segmentation.")
    parser.add_argument("--weights", type=Path, default=MODEL_WEIGHTS, help="Path to model .pth checkpoint.")
    parser.add_argument("--preproc-dir", type=Path, default=PREPROC_DIR, help="Directory containing preprocessed .npz files.")
    parser.add_argument("--out-dir", type=Path, default=EVAL_DIR, help="Directory to save evaluation figures.")
    parser.add_argument("--case", type=str, default=None, help="Specific patient ID (stem or .npz filename).")
    parser.add_argument("--seed", type=int, default=None, help="Optional RNG seed for reproducible random case selection.")
    parser.add_argument("--dpi", type=int, default=300, help="Output figure DPI.")
    parser.add_argument("--no-show", action="store_true", help="Save figure without opening an interactive window.")
    return parser.parse_args()


def load_model(weights_path: Path, device: str) -> SegResNet:
    if not weights_path.is_file():
        raise FileNotFoundError(f"Model weights not found: {weights_path}")
    model = SegResNet(
        spatial_dims=3,
        init_filters=16,
        in_channels=4,
        out_channels=4,
        dropout_prob=0.2,
        blocks_down=(1, 2, 2, 4),
        blocks_up=(1, 1, 1),
    )
    # Load on CPU first so weights are only transferred to GPU once
    state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    return model.to(device).eval()


def pick_random_case(preproc_dir: Path) -> Path:
    if not preproc_dir.is_dir():
        raise FileNotFoundError(f"Preprocessed directory not found: {preproc_dir}")
    chosen: Optional[str] = None
    count = 0
    with os.scandir(preproc_dir) as entries:
        for entry in entries:
            if entry.is_file() and entry.name.endswith(".npz"):
                count += 1
                if random.randrange(count) == 0:
                    chosen = entry.path
    if chosen is None:
        raise FileNotFoundError(f"No preprocessed .npz files found in {preproc_dir}")
    return Path(chosen)


def resolve_case(preproc_dir: Path, case: Optional[str]) -> Path:
    if case is None:
        return pick_random_case(preproc_dir)
    filename = case if case.endswith(".npz") else f"{case}.npz"
    case_path = preproc_dir / filename
    if not case_path.is_file():
        raise FileNotFoundError(f"Requested case not found: {case_path}")
    return case_path


def predict_slice(model: SegResNet, image: np.ndarray, best_z: int, device: str) -> np.ndarray:
    use_cuda = device == "cuda"
    with torch.inference_mode(), torch.amp.autocast(
        device_type="cuda" if use_cuda else "cpu", enabled=use_cuda
    ):
        img_tensor = torch.from_numpy(image).unsqueeze(0).to(device, non_blocking=use_cuda)
        logits = model(img_tensor)
        pred_2d = logits[0, :, :, :, best_z].argmax(dim=0).to(torch.uint8).cpu().numpy()
    pred_2d[pred_2d == 3] = 4
    return pred_2d


def compute_slice_dice(gt_2d: np.ndarray, pred_2d: np.ndarray) -> Dict[str, Optional[float]]:
    subregions = (
        ("WT", gt_2d > 0, pred_2d > 0),
        ("TC", (gt_2d == 1) | (gt_2d == 3) | (gt_2d == 4), (pred_2d == 1) | (pred_2d == 3) | (pred_2d == 4)),
        ("ET", (gt_2d == 3) | (gt_2d == 4), (pred_2d == 3) | (pred_2d == 4)),
    )
    scores: Dict[str, Optional[float]] = {}
    for name, gt_mask, pred_mask in subregions:
        denom = int(np.count_nonzero(gt_mask)) + int(np.count_nonzero(pred_mask))
        if denom == 0:
            scores[name] = None
        else:
            inter = int(np.count_nonzero(gt_mask & pred_mask))
            scores[name] = 2.0 * inter / denom
    return scores


def render_figure(
    patient_id: str,
    best_z: int,
    img_2d_flair: np.ndarray,
    gt_2d: np.ndarray,
    pred_2d: np.ndarray,
    dice_scores: Dict[str, Optional[float]],
) -> plt.Figure:
    flair_vmin = float(img_2d_flair.min())
    flair_vmax = float(img_2d_flair.max())
    dice_str = " | ".join(
        f"{k}={v:.3f}" if v is not None else f"{k}=N/A" for k, v in dice_scores.items()
    )

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    panels = (
        (f"{patient_id} (FLAIR, z={best_z})", None),
        ("Ground Truth (Human Expert)", gt_2d),
        (f"Model Prediction ({dice_str})", pred_2d),
    )

    for ax, (title, overlay) in zip(axes, panels):
        ax.imshow(img_2d_flair, cmap="gray", vmin=flair_vmin, vmax=flair_vmax)
        if overlay is not None:
            ax.imshow(overlay, cmap=BRATS_CMAP, vmin=0, vmax=4, interpolation="nearest")
        ax.set_title(title)
        ax.axis("off")

    fig.legend(handles=LEGEND_ELEMENTS, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.05))
    fig.suptitle("Real-Time Brain Tumor Segmentation Inference", fontweight="bold", fontsize=14)
    fig.tight_layout(rect=[0, 0.1, 1, 0.95])
    return fig


def main() -> None:
    args = parse_args()
    if args.seed is not None:
        random.seed(args.seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Select patient volume before loading heavy model weights (fail-fast)
    selected_case = resolve_case(args.preproc_dir, args.case)
    patient_id = selected_case.stem

    # 2. Initialize and load SegResNet safely
    print(f"Loading best model weights from: {args.weights.name}...")
    model = load_model(args.weights, DEVICE)
    print(f"Running inference on patient: {patient_id}")

    with np.load(selected_case) as data:
        image = np.ascontiguousarray(data["image"], dtype=np.float32)  # (4, H, W, D)
        gt_seg = data["seg"]                                           # (H, W, D)

        # 3. Find the axial slice with the largest tumor cross-section and keep only its 2D mask
        z_sums = np.count_nonzero(gt_seg, axis=(0, 1))
        best_z = int(np.argmax(z_sums)) if z_sums.any() else gt_seg.shape[2] // 2
        gt_2d = np.rot90(np.asarray(gt_seg[:, :, best_z], dtype=np.uint8)).copy()

    # 4. Run inference and extract only the required 2D slices before freeing 3D arrays
    print("Passing 3D volume through the model...")
    pred_2d = np.rot90(predict_slice(model, image, best_z, DEVICE))

    print(f"Plotting axial slice {best_z} (largest tumor area)...")
    img_2d_flair = np.rot90(image[3, :, :, best_z]).copy()
    del image, model

    # 5. Compute slice-level Dice metrics, plot, and save
    dice_scores = compute_slice_dice(gt_2d, pred_2d)
    dice_summary = ", ".join(
        f"{k}={v:.4f}" if v is not None else f"{k}=N/A" for k, v in dice_scores.items()
    )
    print(f"Slice {best_z} Dice: {dice_summary}")

    fig = render_figure(patient_id, best_z, img_2d_flair, gt_2d, pred_2d, dice_scores)
    save_path = args.out_dir / f"{patient_id}.png"
    fig.savefig(save_path, dpi=args.dpi, bbox_inches="tight")
    print(f"Evaluation plot successfully saved to: {save_path}")

    if not args.no_show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()