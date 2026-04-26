
import json, numpy as np, torch
from torch.utils.data import Dataset
from pathlib import Path

class SeqDataset(Dataset):
    def __init__(self, manifest_csv, class_map_json, file_root=".", paths=None, normalize_stats=None):
        import pandas as pd
        self.df = pd.read_csv(manifest_csv)
        if paths is not None:
            self.df = self.df[self.df['path'].isin(paths)].reset_index(drop=True)
        with open(class_map_json) as f:
            self.cls_map = json.load(f)
        self.file_root = file_root
        self.normalize_stats = normalize_stats  # dict with 'mean', 'std' of shape (C,)

    def _load_txt(self, rel_path):
        p = Path(self.file_root, rel_path)
        arr = np.loadtxt(p.as_posix(), dtype=np.float32)  # (T,C)
        return arr

    def __len__(self): return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        x = self._load_txt(r['path'])  # (T,C)
        if self.normalize_stats is not None:
            mu = self.normalize_stats['mean']; sd = self.normalize_stats['std']
            x = (x - mu) / (sd + 1e-8)
        y = int(self.cls_map[r['gesture']])
        length = x.shape[0]
        return torch.from_numpy(x), torch.tensor(y, dtype=torch.long), length

def pad_collate(batch):
    xs, ys, ls = zip(*batch)
    maxT = max(int(l) for l in ls)
    C = xs[0].shape[1]
    B = len(xs)
    pad = torch.zeros(B, maxT, C, dtype=xs[0].dtype)
    mask = torch.ones(B, maxT, dtype=torch.bool)
    for i, x in enumerate(xs):
        T = x.shape[0]
        pad[i, :T] = x
        mask[i, :T] = False
    return pad, torch.stack(ys), torch.tensor(ls, dtype=torch.long), mask
