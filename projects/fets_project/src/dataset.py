import os, json
import numpy as np
import torch
from torch.utils.data import Dataset

class BraTSPreprocDataset(Dataset):
    def __init__(self, case_list, preproc_dir, text_emb_map, transform=None):
        self.case_list = case_list
        self.preproc_dir = preproc_dir
        self.text_emb_map = text_emb_map
        self.transform = transform

    def __len__(self):
        return len(self.case_list)

    def __getitem__(self, idx):
        case = self.case_list[idx]
        data = np.load(os.path.join(self.preproc_dir, case + ".npz"))
        image = data['image'].astype(np.float32)  # C,H,W,D
        seg = data['seg'].astype(np.int64)
        text_emb = np.array(self.text_emb_map[case], dtype=np.float32)
        sample = {'image': torch.from_numpy(image), 'seg': torch.from_numpy(seg), 'text_emb': torch.from_numpy(text_emb)}
        return sample