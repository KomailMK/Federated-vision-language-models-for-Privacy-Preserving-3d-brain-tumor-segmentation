import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import zoom
from tqdm import tqdm

DEFAULT_SEQUENCES = ("t1", "t1ce", "t2", "flair")
TARGET_SPACING = (1.0, 1.0, 1.0)
TARGET_SHAPE = (128, 128, 128)


def load_nifti(path: Path, is_mask: bool = False) -> tuple[np.ndarray, tuple[float, ...]]:
    img = nib.load(path)
    data = img.get_fdata(caching="unchanged", dtype=np.float32)
    if is_mask:
        data = np.rint(data).astype(np.uint8)
    spacing = tuple(float(z) for z in img.header.get_zooms()[:3])
    return data, spacing


def resample(
    img: np.ndarray,
    current_spacing: tuple[float, ...],
    target_spacing: tuple[float, ...] = TARGET_SPACING,
    order: int = 1,
) -> np.ndarray:
    if np.allclose(current_spacing, target_spacing, atol=1e-3):
        return img
    zoom_factors = tuple(c / t for c, t in zip(current_spacing, target_spacing))
    return zoom(img, zoom_factors, order=order, prefilter=(order > 1))


def zscore_norm_inplace(img: np.ndarray) -> np.ndarray:
    mean = float(img.mean(dtype=np.float64))
    std = float(img.std(dtype=np.float64))
    img -= mean
    if std > 0.0:
        img /= std
    return img


def center_crop_or_pad(
    img: np.ndarray,
    target_shape: tuple[int, int, int],
    out: np.ndarray | None = None,
) -> np.ndarray:
    if out is None:
        if img.shape == target_shape:
            return img
        out = np.zeros(target_shape, dtype=img.dtype)

    src_slices = []
    dst_slices = []
    for src, tgt in zip(img.shape, target_shape):
        if src >= tgt:
            start = (src - tgt) // 2
            src_slices.append(slice(start, start + tgt))
            dst_slices.append(slice(0, tgt))
        else:
            pad_before = (tgt - src) // 2
            src_slices.append(slice(0, src))
            dst_slices.append(slice(pad_before, pad_before + src))

    out[tuple(dst_slices)] = img[tuple(src_slices)]
    return out


def find_modality_file(case_dir: Path, case_id: str, seq: str) -> Path:
    """Finds the NIfTI file regardless of prefix or case sensitivity."""
    seq_lower = seq.lower()
    candidates = dict.fromkeys((
        f"{case_id}_{seq_lower}.nii.gz",
        f"{case_id}_{seq}.nii.gz",
        f"{seq_lower}.nii.gz",
        f"{seq}.nii.gz",
    ))
    for name in candidates:
        p = case_dir / name
        if p.exists():
            return p
    raise FileNotFoundError(
        f"Could not find {seq} in {case_dir}. Files present: {os.listdir(case_dir)}"
    )


def preprocess_case(
    case_dir: Path | str,
    out_dir: Path | str,
    partition_id: int | None = None,
    sequences: tuple[str, ...] = DEFAULT_SEQUENCES,
    target_spacing: tuple[float, ...] = TARGET_SPACING,
    target_shape: tuple[int, int, int] = TARGET_SHAPE,
) -> Path:
    case_dir = Path(case_dir)
    case_id = case_dir.name

    # Pre-allocate the 4D output buffer to eliminate np.stack and per-axis padding copies
    image_stack = np.zeros((len(sequences), *target_shape), dtype=np.float32)
    for idx, seq in enumerate(sequences):
        p = find_modality_file(case_dir, case_id, seq)
        data, spacing = load_nifti(p, is_mask=False)
        data = resample(data, spacing, target_spacing, order=1)
        zscore_norm_inplace(data)
        center_crop_or_pad(data, target_shape, out=image_stack[idx])

    seg_p = find_modality_file(case_dir, case_id, "seg")
    seg, sps = load_nifti(seg_p, is_mask=True)
    seg = resample(seg, sps, target_spacing, order=0)
    seg = center_crop_or_pad(seg, target_shape)

    out_path = Path(out_dir) / f"{case_id}.npz"
    np.savez_compressed(
        out_path,
        image=image_stack,
        seg=seg,
        partition_id=-1 if partition_id is None else partition_id,
    )
    return out_path


def _preprocess_worker(args: tuple[Path, Path, int]) -> Path:
    case_dir, out_dir, part_id = args
    return preprocess_case(case_dir, out_dir, partition_id=part_id)


def main() -> None:
    training_dir = Path(r"update to your path accordingly")
    out_dir = Path(r"update to your path accordingly")
    out_dir.mkdir(parents=True, exist_ok=True)

    part_df = pd.read_csv(training_dir / "partitioning_1.csv", usecols=["Subject_ID", "Partition_ID"])
    tasks = [
        (training_dir / str(subject_id), out_dir, int(part_id))
        for subject_id, part_id in zip(part_df["Subject_ID"], part_df["Partition_ID"])
    ]

    max_workers = max(1, (os.cpu_count() or 2) - 1)
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        future_to_case = {executor.submit(_preprocess_worker, t): t[0] for t in tasks}
        for future in tqdm(as_completed(future_to_case), total=len(tasks)):
            case_dir = future_to_case[future]
            try:
                future.result()
            except Exception as e:
                print(f"Error {case_dir}: {e}")


if __name__ == "__main__":
    main()