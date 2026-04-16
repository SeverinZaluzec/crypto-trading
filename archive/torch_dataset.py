"""
PyTorch Dataset for cross-sectional crypto training data.

Generates fixed-length sequences lazily from the stacked DataFrame —
no pre-computed sequence tensor, so RAM usage stays at ~DataFrame size.

Sequences never cross segment or symbol boundaries (gap-safe).
NaN feature values (microstructure columns on historic rows) are filled with 0.

Usage:
    from torch_dataset import CryptoDataset
    from data_loader import FEATURE_COLS_ALL
    from dataset import LABEL_COL

    ds = CryptoDataset(train_df, FEATURE_COLS_ALL, LABEL_COL, seq_len=60)
    loader = DataLoader(ds, batch_size=512, shuffle=True, pin_memory=True)

    for x, y in loader:
        # x: (batch, seq_len, n_features)  float32
        # y: (batch,)                       float32  {0, 1}
"""

import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm


class CryptoDataset(Dataset):
    """
    Lazily generates (sequence, label) pairs from a stacked multi-market DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Output of build_dataset(). Must contain feature_cols, label_col,
        'symbol', and 'segment' columns.
    feature_cols : list[str]
        Ordered list of feature column names — becomes the last dimension of x.
    label_col : str
        Binary label column (NaN rows are excluded from sampling).
    seq_len : int
        Number of timesteps per sequence (bars before and including the target).
    """

    def __init__(self, df, feature_cols: list[str], label_col: str, seq_len: int = 60):
        self.seq_len      = seq_len
        self.n_features   = len(feature_cols)

        # Storage: one numpy array per (symbol, segment) group
        self._feat_arrays: list[np.ndarray] = []   # (n_rows, n_features) float32
        self._label_arrays: list[np.ndarray] = []  # (n_rows,) float32

        # Valid samples: (group_idx, end_pos_within_group)
        self._samples: list[tuple[int, int]] = []
        self._df_indices: list[int] = []   # original df index for each sample

        groups = df.groupby(["symbol", "segment"], sort=False)
        n_groups = df.groupby(["symbol", "segment"]).ngroups
        for g_idx, (_, grp) in enumerate(tqdm(groups, total=n_groups, desc="Building dataset", unit="seg")):
            orig_indices = grp.index.values   # save before reset
            grp = grp.reset_index(drop=True)

            feats = np.nan_to_num(grp[feature_cols].to_numpy(dtype=np.float32), nan=0.0)

            labels = grp[label_col].to_numpy(dtype=np.float32)

            self._feat_arrays.append(feats)
            self._label_arrays.append(labels)

            # Valid positions: index >= seq_len-1 and label is not NaN
            valid = np.where(~np.isnan(labels[seq_len - 1:]))[0] + (seq_len - 1)
            self._samples.extend((g_idx, int(i)) for i in valid)
            self._df_indices.extend(int(orig_indices[i]) for i in valid)

    def __len__(self) -> int:
        return len(self._samples)

    def df_indices(self) -> np.ndarray:
        """Original df row indices for each sample — use to map probas back to df."""
        return np.array(self._df_indices, dtype=np.int64)

    def __getitem__(self, idx: int):
        g_idx, end = self._samples[idx]
        start = end - self.seq_len + 1

        x = self._feat_arrays[g_idx][start : end + 1]   # (seq_len, n_features)
        y = self._label_arrays[g_idx][end]               # scalar

        return torch.from_numpy(x.copy()), torch.tensor(y)
