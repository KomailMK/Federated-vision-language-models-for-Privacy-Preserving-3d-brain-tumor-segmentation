import os
from pathlib import Path
import pandas as pd
import numpy as np
from tqdm import tqdm
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    Orientationd,
    Spacingd,
    CropForegroundd,
    ResizeWithPadOrCropd,
    NormalizeIntensityd,
)

def build_monai_pipeline(target_spacing=(1.0, 1.0, 1.0), target_shape=(128, 128, 128)):
    return Compose([
        # 1. Load 4 modalities into a 4-channel tensor and seg into a 1-channel tensor
        LoadImaged(keys=["image", "seg"], image_only=True),
        EnsureChannelFirstd(keys=["image", "seg"]),
        
        # 2. Standardize physical orientation to RAS (Right-Anterior-Superior)
        Orientationd(keys=["image", "seg"], axcodes="RAS"),
        
        # 3. Affine-aware physical resampling (bilinear for MRI, nearest for seg mask)
        Spacingd(
            keys=["image", "seg"],
            pixdim=target_spacing,
            mode=("bilinear", "nearest"),
        ),
        
        # 4. Crop empty background air around the brain bounding box first
        CropForegroundd(keys=["image", "seg"], source_key="image"),
        
        # 5. Z-score normalize ONLY non-zero brain voxels independently per modality
        NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
        
        # 6. Center crop or pad around the brain to exact target_shape
        ResizeWithPadOrCropd(keys=["image", "seg"], spatial_size=target_shape),
    ])

def find_file(case_dir, case_id, suffix):
    for candidate in [f"{case_id}_{suffix}.nii.gz", f"{suffix}.nii.gz"]:
        p = case_dir / candidate
        if p.exists():
            return str(p)
    raise FileNotFoundError(f"Missing {suffix} in {case_dir}")

def preprocess_case_monai(case_dir, out_dir, transform, sequences=['t1', 't1ce', 't2', 'flair']):
    case_dir = Path(case_dir)
    case_id = case_dir.name

    data_dict = {
        "image": [find_file(case_dir, case_id, seq) for seq in sequences],
        "seg": find_file(case_dir, case_id, "seg"),
    }

    # Execute MONAI pipeline
    result = transform(data_dict)

    # Convert MetaTensor to standard NumPy arrays matching preprocess.py format:
    # image: (4, 128, 128, 128) float32 | seg: (128, 128, 128) uint8
    image_stack = result["image"].numpy().astype(np.float32)
    seg_mask = result["seg"].numpy()[0].astype(np.uint8)

    out_path = Path(out_dir) / f"{case_id}.npz"
    np.savez_compressed(out_path, image=image_stack, seg=seg_mask)
    return out_path

if __name__ == "__main__":
    training_dir = Path(r"C:\Users\komik\Downloads\RESEARCH\projects\fets_project\data_raw\training\MICCAI_FeTS2022_TrainingData")
    out_dir = Path(r"C:\Users\komik\Downloads\RESEARCH\projects\fets_project\data_preproc\monai")
    out_dir.mkdir(parents=True, exist_ok=True)

    transform = build_monai_pipeline(target_spacing=(1.0, 1.0, 1.0), target_shape=(128, 128, 128))
    part_df = pd.read_csv(training_dir / "partitioning_1.csv")

    for _, row in tqdm(part_df.iterrows(), total=len(part_df)):
        case_dir = training_dir / row["Subject_ID"]
        try:
            preprocess_case_monai(case_dir, out_dir, transform)
        except Exception as e:
            print("Error", case_dir, e)