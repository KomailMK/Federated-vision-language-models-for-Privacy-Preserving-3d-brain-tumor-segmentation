import os
from pathlib import Path
import pandas as pd
import nibabel as nib
import numpy as np
from scipy.ndimage import zoom
from tqdm import tqdm

def load_nifti(path):
    img = nib.load(str(path))
    data = img.get_fdata().astype(np.float32)
    spacing = img.header.get_zooms()[:3]
    return data, spacing

def resample(img, current_spacing, target_spacing=(1.0, 1.0, 1.0), order=1):
    if np.allclose(current_spacing, target_spacing):
        return img
    zoom_factors = [c / t for c, t in zip(current_spacing, target_spacing)]
    return zoom(img, zoom_factors, order=order)

def zscore_norm(img):
    m = img.mean()
    s = img.std()
    if s == 0:
        return img - m
    return (img - m) / s

def center_crop_or_pad(img, target_shape):
    for axis in range(3):
        src = img.shape[axis]
        tgt = target_shape[axis]
        if src >= tgt:
            start = (src - tgt) // 2
            sl = slice(start, start + tgt)
            if axis == 0:
                img = img[sl, :, :]
            elif axis == 1:
                img = img[:, sl, :]
            else:
                img = img[:, :, sl]
        else:
            pad_before = (tgt - src) // 2
            pad_after = tgt - src - pad_before
            pad_width = [(0, 0), (0, 0), (0, 0)]
            pad_width[axis] = (pad_before, pad_after)
            img = np.pad(img, pad_width, mode='constant')
    return img

def find_modality_file(case_dir, case_id, seq):
    """Finds the NIfTI file regardless of prefix or case sensitivity."""
    candidates = [
        case_dir / f"{case_id}_{seq.lower()}.nii.gz",
        case_dir / f"{case_id}_{seq}.nii.gz",
        case_dir / f"{seq.lower()}.nii.gz",
        case_dir / f"{seq}.nii.gz",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"Could not find {seq} in {case_dir}. Files present: {os.listdir(case_dir)}")

def preprocess_case(case_dir, out_dir, partition_id=None, sequences=['t1', 't1ce', 't2', 'flair'], target_spacing=(1.0, 1.0, 1.0), target_shape=(128, 128, 128)):
    case_dir = Path(case_dir)
    case_id = case_dir.name
    imgs = []

    for seq in sequences:
        p = find_modality_file(case_dir, case_id, seq)
        data, spacing = load_nifti(p)
        data = resample(data, spacing, target_spacing, order=1)
        data = zscore_norm(data)
        data = center_crop_or_pad(data, target_shape)
        imgs.append(data)

    seg_p = find_modality_file(case_dir, case_id, "seg")
    seg, sps = load_nifti(seg_p)
    seg = resample(seg, sps, target_spacing, order=0)  # Nearest-neighbor to preserve mask labels (0, 1, 2, 4)
    seg = center_crop_or_pad(seg, target_shape)

    image_stack = np.stack(imgs, axis=0)  # (C, H, W, D)
    out_path = Path(out_dir) / f"{case_id}.npz"
    np.savez_compressed(
        out_path,
        image=image_stack,
        seg=seg.astype(np.uint8),
        partition_id=partition_id if partition_id is not None else -1
    )
    return out_path

if __name__ == "__main__":
    training_dir = Path(r"C:\Users\komik\Downloads\RESEARCH\projects\fets_project\data_raw\training\MICCAI_FeTS2022_TrainingData")
    out_dir = Path(r"C:\Users\komik\Downloads\RESEARCH\projects\fets_project\data_preproc")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load subjects from partitioning_1.csv (or partitioning_2.csv)
    part_df = pd.read_csv(training_dir / "partitioning_1.csv")

    for _, row in tqdm(part_df.iterrows(), total=len(part_df)):
        subject_id = row["Subject_ID"]
        part_id = int(row["Partition_ID"])
        case_dir = training_dir / subject_id
        try:
            preprocess_case(case_dir, out_dir, partition_id=part_id)
        except Exception as e:
            print("Error", case_dir, e)