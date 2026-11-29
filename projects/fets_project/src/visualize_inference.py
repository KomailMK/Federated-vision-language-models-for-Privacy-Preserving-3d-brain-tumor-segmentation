import random
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

# Ensure project root is in path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from monai.networks.nets import SegResNet

# --- Configuration ---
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


def main() -> None:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Loading best model weights from: {MODEL_WEIGHTS.name}...")

    # 1. Initialize and load SegResNet safely
    model = SegResNet(
        spatial_dims=3,
        init_filters=16,
        in_channels=4,
        out_channels=4,
        dropout_prob=0.2,
        blocks_down=(1, 2, 2, 4),
        blocks_up=(1, 1, 1),
    ).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_WEIGHTS, map_location=DEVICE, weights_only=True))
    model.eval()

    # 2. Select and load a random patient volume
    all_cases = list(PREPROC_DIR.glob("*.npz"))
    if not all_cases:
        raise FileNotFoundError(f"No preprocessed .npz files found in {PREPROC_DIR}")

    random_case = random.choice(all_cases)
    patient_id = random_case.stem
    print(f"Running inference on patient: {patient_id}")

    with np.load(random_case) as data:
        image = np.asarray(data["image"], dtype=np.float32)  # (4, H, W, D)
        gt_seg = np.asarray(data["seg"], dtype=np.uint8)     # (H, W, D)

    # 3. Find the axial slice with the largest tumor cross-section first
    z_sums = np.count_nonzero(gt_seg, axis=(0, 1))
    best_z = int(np.argmax(z_sums)) if z_sums.any() else gt_seg.shape[2] // 2

    # 4. Run inference and slice/argmax only the target 2D slice on device
    print("Passing 3D volume through the model...")
    with torch.inference_mode(), torch.amp.autocast(device_type=DEVICE, enabled=(DEVICE == "cuda")):
        img_tensor = torch.from_numpy(image).unsqueeze(0).to(DEVICE)
        logits = model(img_tensor)
        pred_2d = logits[0, :, :, :, best_z].argmax(dim=0).to(torch.uint8).cpu().numpy()

    pred_2d[pred_2d == 3] = 4

    # 5. Extract and orient only the required 2D slices
    print(f"Plotting axial slice {best_z} (largest tumor area)...")
    img_2d_flair = np.rot90(image[3, :, :, best_z])
    gt_2d = np.rot90(gt_seg[:, :, best_z])
    pred_2d = np.rot90(pred_2d)

    # 6. Plot and save
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    panels = [
        (f"{patient_id} (FLAIR)", None),
        ("Ground Truth (Human Expert)", gt_2d),
        ("Model Prediction", pred_2d),
    ]

    for ax, (title, overlay) in zip(axes, panels):
        ax.imshow(img_2d_flair, cmap="gray")
        if overlay is not None:
            ax.imshow(overlay, cmap=BRATS_CMAP, vmin=0, vmax=4, interpolation="nearest")
        ax.set_title(title)
        ax.axis("off")

    legend_elements = [
        Patch(facecolor="red", label="Necrotic Core (1)"),
        Patch(facecolor="green", label="Edema (2)"),
        Patch(facecolor="yellow", label="Enhancing (4)"),
    ]
    fig.legend(handles=legend_elements, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.05))
    fig.suptitle("Real-Time Brain Tumor Segmentation Inference", fontweight="bold", fontsize=14)
    fig.tight_layout(rect=[0, 0.1, 1, 0.95])

    save_path = EVAL_DIR / f"{patient_id}.png"
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"Evaluation plot successfully saved to: {save_path}")

    plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()