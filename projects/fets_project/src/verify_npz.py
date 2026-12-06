import random
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm

def verify_and_visualize(
    # preproc_dir=r"C:\Users\komik\Downloads\RESEARCH\projects\fets_project\data_preproc",
    preproc_dir=r"C:\Users\komik\Downloads\RESEARCH\projects\fets_project\data_preproc\monai",
    num_samples=4,
    # save_path="preproc_check.png"
    save_path="preproc_check_monai.png"
):
    preproc_dir = Path(preproc_dir)
    npz_files = sorted(list(preproc_dir.glob("*.npz")))

    if not npz_files:
        print(f"No .npz files found in {preproc_dir}")
        return

    print(f"Found {len(npz_files)} preprocessed .npz files.")
    sample_files = random.sample(npz_files, min(num_samples, len(npz_files)))

    sequences = ['T1', 'T1ce', 'T2', 'FLAIR']
    
    # Discrete colormap for BraTS/FeTS labels: 0=Bg, 1=NCR/NET (Red), 2=ED (Green), 4=ET (Yellow)
    colors = ['black', '#e41a1c', '#4daf4a', '#377eb8', '#ffff33']
    cmap_seg = ListedColormap(colors)
    norm_seg = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5, 4.5], cmap_seg.N)

    fig, axes = plt.subplots(
        len(sample_files), 6,
        figsize=(18, 3.2 * len(sample_files)),
        squeeze=False
    )

    for row_idx, fpath in enumerate(sample_files):
        data = np.load(fpath)
        img = data["image"]  # Expected: (4, 128, 128, 128), float32
        seg = data["seg"]    # Expected: (128, 128, 128), uint8

        unique_labels = np.unique(seg)
        tumor_voxels = int(np.sum(seg > 0))

        # Terminal diagnostic print
        print(f"\n--- {fpath.name} ---")
        print(f"  image shape : {img.shape} | dtype: {img.dtype} | min: {img.min():.2f}, max: {img.max():.2f}")
        print(f"  seg shape   : {seg.shape}   | dtype: {seg.dtype} | unique labels: {unique_labels}")
        print(f"  tumor voxels: {tumor_voxels}")
        if 3 in unique_labels or not set(unique_labels).issubset({0, 1, 2, 4}):
            print("  [WARNING] Unexpected label(s) detected in seg! Check if order=0 was used when resampling seg.")

        # Find the axial slice (axis 2) with the largest tumor cross-section
        if tumor_voxels > 0:
            best_slice = int(np.argmax(np.sum(seg > 0, axis=(0, 1))))
        else:
            best_slice = seg.shape[2] // 2

        # Plot the 4 MRI modalities
        for c in range(4):
            ax = axes[row_idx, c]
            slice_img = np.rot90(img[c, :, :, best_slice])
            ax.imshow(slice_img, cmap="gray")
            ax.set_title(f"{fpath.stem}\n{sequences[c]} (z={best_slice})", fontsize=9)
            ax.axis("off")

        # Plot raw Segmentation Mask
        ax_seg = axes[row_idx, 4]
        slice_seg = np.rot90(seg[:, :, best_slice])
        ax_seg.imshow(slice_seg, cmap=cmap_seg, norm=norm_seg, interpolation="nearest")
        ax_seg.set_title(f"Seg Mask\nLabels: {list(unique_labels)}", fontsize=9)
        ax_seg.axis("off")

        # Plot Overlay (T1ce + Segmentation)
        ax_ov = axes[row_idx, 5]
        t1ce_slice = np.rot90(img[1, :, :, best_slice])
        ax_ov.imshow(t1ce_slice, cmap="gray")
        masked_seg = np.ma.masked_where(slice_seg == 0, slice_seg)
        ax_ov.imshow(masked_seg, cmap=cmap_seg, norm=norm_seg, alpha=0.55, interpolation="nearest")
        ax_ov.set_title("T1ce + Seg Overlay\n(Red=1, Grn=2, Yel=4)", fontsize=9)
        ax_ov.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"\nSaved verification figure to: {Path(save_path).resolve()}")
    plt.show()

if __name__ == "__main__":
    verify_and_visualize()