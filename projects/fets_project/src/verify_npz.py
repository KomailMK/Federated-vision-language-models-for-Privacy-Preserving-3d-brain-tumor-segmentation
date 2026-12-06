import argparse
import random
from pathlib import Path
from typing import Optional, Union

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap, to_rgba

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PREPROC_DIR = PROJECT_ROOT / "data_preproc" / "monai"
DEFAULT_SAVE_PATH = PROJECT_ROOT / "preproc_check_monai.png"
SEQUENCES = ("T1", "T1ce", "T2", "FLAIR")
SEG_COLORS = ("black", "#e41a1c", "#4daf4a", "#377eb8", "#ffff33")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify and visualize preprocessed 3D BraTS/FeTS .npz volumes."
    )
    parser.add_argument(
        "--preproc-dir",
        type=Path,
        default=DEFAULT_PREPROC_DIR,
        help="Directory containing preprocessed .npz files.",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=4,
        help="Number of random .npz cases to inspect and plot.",
    )
    parser.add_argument(
        "--save-path",
        type=Path,
        default=DEFAULT_SAVE_PATH,
        help="Output path for the verification PNG figure.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed for reproducible case sampling.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=150,
        help="Output figure DPI.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Save verification figure without opening an interactive window.",
    )
    return parser.parse_args()


def verify_and_visualize(
    preproc_dir: Union[str, Path] = DEFAULT_PREPROC_DIR,
    num_samples: int = 4,
    save_path: Union[str, Path] = DEFAULT_SAVE_PATH,
    seed: Optional[int] = None,
    dpi: int = 150,
    show: bool = True,
) -> None:
    if num_samples <= 0:
        raise ValueError(f"num_samples must be positive, got {num_samples}")

    preproc_dir = Path(preproc_dir)
    if not preproc_dir.is_dir():
        raise FileNotFoundError(f"Preprocessed directory not found: {preproc_dir}")

    save_path = Path(save_path)
    npz_files = sorted(preproc_dir.glob("*.npz"))

    if not npz_files:
        print(f"No .npz files found in {preproc_dir}")
        return

    print(f"Found {len(npz_files)} preprocessed .npz files.")
    rng = random.Random(seed) if seed is not None else random
    sample_files = rng.sample(npz_files, min(num_samples, len(npz_files)))

    # Discrete colormaps for BraTS/FeTS labels: 0=Bg, 1=NCR/NET (Red), 2=ED (Green), 4=ET (Yellow)
    cmap_seg = ListedColormap(SEG_COLORS)
    cmap_overlay = ListedColormap([(0.0, 0.0, 0.0, 0.0)] + [to_rgba(c, 0.55) for c in SEG_COLORS[1:]])
    norm_seg = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5, 4.5], cmap_seg.N)

    fig, axes = plt.subplots(
        len(sample_files), 6,
        figsize=(18, 3.2 * len(sample_files)),
        squeeze=False,
    )

    for row_idx, fpath in enumerate(sample_files):
        with np.load(fpath) as data:
            if "image" not in data or "seg" not in data:
                print(f"\n--- {fpath.name} ---")
                print(f"  [WARNING] Missing 'image' or 'seg' key (found: {list(data.files)}); skipping.")
                for col_idx in range(6):
                    axes[row_idx, col_idx].axis("off")
                continue
            img = data["image"]  # Expected: (4, 128, 128, 128), float32
            seg = data["seg"]    # Expected: (128, 128, 128), uint8

        print(f"\n--- {fpath.name} ---")
        if img.ndim != 4 or img.shape[0] != 4 or seg.ndim != 3 or img.shape[1:] != seg.shape:
            print(f"  [WARNING] Shape mismatch: image={img.shape}, seg={seg.shape}; skipping plot.")
            for col_idx in range(6):
                axes[row_idx, col_idx].axis("off")
            continue

        unique_labels = [int(v) for v in np.unique(seg)]
        z_counts = np.count_nonzero(seg, axis=(0, 1))
        tumor_voxels = int(z_counts.sum())
        has_nonfinite = not np.isfinite(img).all()

        # Terminal diagnostic print
        print(f"  image shape : {img.shape} | dtype: {img.dtype} | min: {np.nanmin(img):.2f}, max: {np.nanmax(img):.2f}")
        print(f"  seg shape   : {seg.shape}   | dtype: {seg.dtype} | unique labels: {unique_labels}")
        print(f"  tumor voxels: {tumor_voxels}")
        if has_nonfinite:
            print("  [WARNING] Non-finite (NaN/Inf) values detected in image volume!")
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
        ax_ov.imshow(slice_seg, cmap=cmap_overlay, norm=norm_seg, interpolation="nearest")
        ax_ov.set_title("T1ce + Seg Overlay\n(Red=1, Grn=2, Yel=4)", fontsize=9)
        ax_ov.axis("off")

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    print(f"\nSaved verification figure to: {save_path.resolve()}")
    if show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    args = parse_args()
    verify_and_visualize(
        preproc_dir=args.preproc_dir,
        num_samples=args.num_samples,
        save_path=args.save_path,
        seed=args.seed,
        dpi=args.dpi,
        show=not args.no_show,
    )