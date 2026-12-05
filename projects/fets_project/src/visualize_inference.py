# src/visualize_inference.py
import sys
import random
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

# Ensure project root is in path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from monai.networks.nets import SegResNet

# --- Configuration ---
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PREPROC_DIR = PROJECT_ROOT / "data_preproc"
# Let's use your best performing model from Ablation A2
MODEL_WEIGHTS = PROJECT_ROOT / "experiments" / "run_lambda_0.1_ep_2" / "models" / "best_global_model.pth"

# --- Output Directory Setup ---
EVAL_DIR = PROJECT_ROOT / "Model Evaluation"
EVAL_DIR.mkdir(parents=True, exist_ok=True)  # Creates the folder outside src safely

print(f"Loading best model weights from: {MODEL_WEIGHTS.name}...")

# 1. Initialize the SegResNet model (Vision backbone)
model = SegResNet(
    spatial_dims=3,
    init_filters=16,
    in_channels=4,
    out_channels=4,
    dropout_prob=0.2,
    blocks_down=(1, 2, 2, 4),
    blocks_up=(1, 1, 1),
).to(DEVICE)

# Load the trained weights
model.load_state_dict(torch.load(MODEL_WEIGHTS, map_location=DEVICE))
model.eval()

# 2. Pick a random patient from your preprocessed data
all_cases = list(PREPROC_DIR.glob("*.npz"))
if not all_cases:
    raise FileNotFoundError(f"No preprocessed .npz files found in {PREPROC_DIR}")

random_case = random.choice(all_cases)
patient_id = random_case.stem
print(f"Running inference on patient: {patient_id}")

# Load the 3D volume
data = np.load(random_case)
image = data['image'].astype(np.float32)  # Shape: (4, 128, 128, 128)
gt_seg = data['seg'].astype(np.int64)     # Shape: (128, 128, 128)

# 3. Run Inference
print("Passing 3D volume through the model...")
with torch.no_grad():
    # Add batch dimension: (1, 4, 128, 128, 128)
    img_tensor = torch.from_numpy(image).unsqueeze(0).to(DEVICE)
    
    # Get logits and take argmax across the class channel
    logits = model(img_tensor)
    pred_seg = logits.argmax(dim=1).cpu().numpy()[0]  # Shape: (128, 128, 128)
    
    # Remap predicted class 3 back to BraTS label 4 (Enhancing Tumor)
    pred_seg[pred_seg == 3] = 4

# 4. Find the best 2D slice to visualize (the one with the largest tumor cross-section)
z_sums = (gt_seg > 0).sum(axis=(0, 1))
best_z = np.argmax(z_sums) if z_sums.max() > 0 else 64

print(f"Plotting axial slice {best_z} (largest tumor area)...")

# Extract the 2D slices
img_2d_t1 = image[0, :, :, best_z]
img_2d_t1ce = image[1, :, :, best_z]
img_2d_t2 = image[2, :, :, best_z]
img_2d_flair = image[3, :, :, best_z]

gt_2d = gt_seg[:, :, best_z]
pred_2d = pred_seg[:, :, best_z]

# Rotate for standard neurological viewing
img_2d_flair = np.rot90(img_2d_flair)
gt_2d = np.rot90(gt_2d)
pred_2d = np.rot90(pred_2d)

# Custom colormap for BraTS (0=Background, 1=Necrotic Core, 2=Edema, 4=Enhancing)
colors = ['black', 'red', 'green', 'black', 'yellow']
cmap = ListedColormap(colors)

# 5. Plotting
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# Plot 1: The Raw MRI (FLAIR modality)
axes[0].imshow(img_2d_flair, cmap="gray")
axes[0].set_title(f"{patient_id} (FLAIR)")
axes[0].axis("off")

# Plot 2: The Human Expert Ground Truth
axes[1].imshow(img_2d_flair, cmap="gray")
axes[1].imshow(np.ma.masked_where(gt_2d == 0, gt_2d), cmap=cmap, alpha=0.6, vmin=0, vmax=4)
axes[1].set_title("Ground Truth (Human Expert)")
axes[1].axis("off")

# Plot 3: Your Model's Prediction
axes[2].imshow(img_2d_flair, cmap="gray")
axes[2].imshow(np.ma.masked_where(pred_2d == 0, pred_2d), cmap=cmap, alpha=0.6, vmin=0, vmax=4)
axes[2].set_title("Model Prediction")
axes[2].axis("off")

# Add a legend
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='red', label='Necrotic Core (1)'),
    Patch(facecolor='green', label='Edema (2)'),
    Patch(facecolor='yellow', label='Enhancing (4)')
]
fig.legend(handles=legend_elements, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.05))

plt.suptitle("Real-Time Brain Tumor Segmentation Inference", fontweight="bold", fontsize=14)
plt.tight_layout(rect=[0, 0.1, 1, 0.95])

# --- Save the plot to the new directory ---
save_path = EVAL_DIR / f"{patient_id}.png"
plt.savefig(save_path, dpi=300, bbox_inches='tight')
print(f"Evaluation plot successfully saved to: {save_path}")

plt.show()