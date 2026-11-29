import os
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset


class BraTSPreprocDataset(Dataset):
    def __init__(
        self,
        case_list: Sequence[str],
        preproc_dir: str | os.PathLike,
        text_emb_map: Mapping[str, Any],
        transform: Callable[[dict[str, torch.Tensor]], dict[str, torch.Tensor]] | None = None,
    ) -> None:
        self.case_list = tuple(case_list)
        self.preproc_dir = Path(preproc_dir)
        self.transform = transform

        # Precompute paths and pack text embeddings into one contiguous tensor once
        base_dir = os.fspath(preproc_dir)
        self._file_paths = tuple(os.path.join(base_dir, f"{case}.npz") for case in self.case_list)
        self._text_embs = (
            torch.stack([torch.as_tensor(text_emb_map[c], dtype=torch.float32) for c in self.case_list])
            if self.case_list
            else torch.empty(0, dtype=torch.float32)
        )

    def __len__(self) -> int:
        return len(self._file_paths)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        with np.load(self._file_paths[idx]) as data:
            # Zero-copy when stored as float32; direct C++ cast for uint8 -> int64
            image = torch.as_tensor(data["image"], dtype=torch.float32)
            seg = torch.as_tensor(data["seg"], dtype=torch.int64)

        sample = {
            "image": image,
            "seg": seg,
            "text_emb": self._text_embs[idx],
        }
        if self.transform is not None:
            sample = self.transform(sample)
        return sample