import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PREPROC_DIR = PROJECT_ROOT / "data_preproc" / "monai"
DEFAULT_SAVE_PATH = PROJECT_ROOT / "preproc_check_monai.png"
SEQUENCES = ("T1", "T1ce", "T2", "FLAIR")


def verify_and_visualize(
    preproc_dir=DEFAULT_PREPROC_DIR,
    num_samples=4,
    save_path=DEFAULT_SAVE_PATH,
):
    preproc_dir = Path(preproc_dir)
    save_path = Path(save_path)
    npz_files = sorted(preproc_dir.glob("*.npz"))

    if not npz_files:
        print(f"No .npz files found in {preproc_dir}")
        return

    print(f"Found {len(npz_files)} preprocessed .npz files.")
    sample_files = random.sample(npz_files, min(num_samples, len(npz_files)))

    # Discrete colormap for BraTS/FeTS labels: 0=Bg, 1=NCR/NET (Red), 2=ED (Green), 4=ET (Yellow)
    colors = ["black", "#e41a1c", "#4daf4a", "#377eb8", "#ffff33"]
    cmap_seg = ListedColormap(colors)
    norm_seg = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5, 4.5], cmap_seg.N)

    fig, axes = plt.subplots(
        len(sample_files), 6,
        figsize=(18, 3.2 * len(sample_files)),
        squeeze=False,
    )

    for row_idx, fpath in enumerate(sample_files):
        with np.load(fpath) as data:
            img = data["image"]  # Expected: (4, 128, 128, 128), float32
            seg = data["seg"]    # Expected: (128, 128, 128), uint8

        unique_labels = [int(v) for v in np.unique(seg)]
        z_counts = np.count_nonzero(seg, axis=(0, 1))
        tumor_voxels = int(z_counts.sum())

        # Terminal diagnostic print
        print(f"\n--- {fpath.name} ---")
        print(f"  image shape : {img.shape} | dtype: {img.dtype} | min: {img.min():.2f}, max: {img.max():.2f}")
        print(f"  seg shape   : {seg.shape}   | dtype: {seg.dtype} | unique labels: {unique_labels}")
        print(f"  tumor voxels: {tumor_voxels}")
        if 3 in unique_labels or not set(unique_labels).issubset({0, 1, 2, 4}):
            print("  [WARNING] Unexpected label(s) detected in seg! Check if order=0 was used when resampling seg.")

        # Find the axial slice (axis 2) with the largest tumor cross-section
        best_slice = int(np.argmax(z_counts)) if tumor_voxels > 0 else seg.shape[2] // 2

        # Plot the 4 MRI modalities and cache T1ce (channel 1) for the overlay panel
        t1ce_slice = None
        for c in range(4):
            ax = axes[row_idx, c]
            slice_img = np.rot90(img[c, :, :, best_slice])
            if c == 1:
                t1ce_slice = slice_img
            ax.imshow(slice_img, cmap="gray")
            ax.set_title(f"{fpath.stem}\n{SEQUENCES[c]} (z={best_slice})", fontsize=9)
            ax.axis("off")

        # Plot raw Segmentation Mask
        ax_seg = axes[row_idx, 4]
        slice_seg = np.rot90(seg[:, :, best_slice])
        ax_seg.imshow(slice_seg, cmap=cmap_seg, norm=norm_seg, interpolation="nearest")
        ax_seg.set_title(f"Seg Mask\nLabels: {unique_labels}", fontsize=9)
        ax_seg.axis("off")

        # Plot Overlay (T1ce + Segmentation)
        ax_ov = axes[row_idx, 5]
        ax_ov.imshow(t1ce_slice, cmap="gray")
        masked_seg = np.ma.masked_where(slice_seg == 0, slice_seg)
        ax_ov.imshow(masked_seg, cmap=cmap_seg, norm=norm_seg, alpha=0.55, interpolation="nearest")
        ax_ov.set_title("T1ce + Seg Overlay\n(Red=1, Grn=2, Yel=4)", fontsize=9)
        ax_ov.axis("off")

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"\nSaved verification figure to: {save_path.resolve()}")
    plt.show()
    plt.close(fig)


if __name__ == "__main__":
    verify_and_visualize()