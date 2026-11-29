import os

# Prevent BLAS/OpenMP thread oversubscription across worker processes
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from monai.transforms import (
    Compose,
    CropForegroundd,
    EnsureChannelFirstd,
    LoadImaged,
    NormalizeIntensityd,
    Orientationd,
    ResizeWithPadOrCropd,
    Spacingd,
)
from tqdm import tqdm

KEYS = ("image", "seg")
DEFAULT_SEQUENCES = ("t1", "t1ce", "t2", "flair")
TARGET_SPACING = (1.0, 1.0, 1.0)
TARGET_SHAPE = (128, 128, 128)

_WORKER_TRANSFORM: Compose | None = None


def build_monai_pipeline(
    target_spacing: tuple[float, float, float] = TARGET_SPACING,
    target_shape: tuple[int, int, int] = TARGET_SHAPE,
) -> Compose:
    return Compose([
        # 1. Load 4 modalities and seg directly as float32
        LoadImaged(keys=KEYS, image_only=True, dtype=np.float32),
        EnsureChannelFirstd(keys=KEYS),
        # 2. Standardize physical orientation to RAS (Right-Anterior-Superior)
        Orientationd(keys=KEYS, axcodes="RAS"),
        # 3. Affine-aware physical resampling in float32 (avoids default float64 cast)
        Spacingd(
            keys=KEYS,
            pixdim=target_spacing,
            mode=("bilinear", "nearest"),
            dtype=np.float32,
        ),
        # 4. Crop empty background air around the brain bounding box
        CropForegroundd(keys=KEYS, source_key="image"),
        # 5. Z-score normalize ONLY non-zero brain voxels independently per modality
        NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
        # 6. Center crop or pad around the brain to exact target_shape
        ResizeWithPadOrCropd(keys=KEYS, spatial_size=target_shape),
    ])


def find_file(case_dir: Path, case_id: str, suffix: str) -> str:
    for candidate in (f"{case_id}_{suffix}.nii.gz", f"{suffix}.nii.gz"):
        p = case_dir / candidate
        if p.exists():
            return str(p)
    raise FileNotFoundError(f"Missing {suffix} in {case_dir}")


def preprocess_case_monai(
    case_dir: Path | str,
    out_dir: Path | str,
    transform: Compose,
    sequences: tuple[str, ...] = DEFAULT_SEQUENCES,
) -> Path:
    case_dir = Path(case_dir)
    case_id = case_dir.name

    data_dict = {
        "image": [find_file(case_dir, case_id, seq) for seq in sequences],
        "seg": find_file(case_dir, case_id, "seg"),
    }

    result = transform(data_dict)

    # Zero-copy float32 view for image; compact uint8 array for mask
    image_stack = np.asarray(result["image"].numpy(), dtype=np.float32)
    seg_mask = result["seg"].numpy()[0].astype(np.uint8, copy=False)

    out_path = Path(out_dir) / f"{case_id}.npz"
    np.savez_compressed(out_path, image=image_stack, seg=seg_mask)
    return out_path


def _init_worker(
    target_spacing: tuple[float, float, float],
    target_shape: tuple[int, int, int],
) -> None:
    global _WORKER_TRANSFORM
    torch.set_num_threads(1)
    _WORKER_TRANSFORM = build_monai_pipeline(target_spacing, target_shape)


def _preprocess_worker(args: tuple[Path, Path]) -> Path:
    case_dir, out_dir = args
    assert _WORKER_TRANSFORM is not None
    return preprocess_case_monai(case_dir, out_dir, _WORKER_TRANSFORM)


def main() -> None:
    training_dir = Path(r"update to your path accordingly")
    out_dir = Path(r"update path")
    out_dir.mkdir(parents=True, exist_ok=True)

    part_df = pd.read_csv(training_dir / "partitioning_1.csv", usecols=["Subject_ID"])
    tasks = [(training_dir / str(sid), out_dir) for sid in part_df["Subject_ID"]]

    max_workers = max(1, (os.cpu_count() or 2) - 1)
    with ProcessPoolExecutor(
        max_workers=max_workers,
        initializer=_init_worker,
        initargs=(TARGET_SPACING, TARGET_SHAPE),
    ) as executor:
        future_to_case = {executor.submit(_preprocess_worker, t): t[0] for t in tasks}
        for future in tqdm(as_completed(future_to_case), total=len(tasks)):
            case_dir = future_to_case[future]
            try:
                future.result()
            except Exception as e:
                print(f"Error {case_dir}: {e}")


if __name__ == "__main__":
    main()