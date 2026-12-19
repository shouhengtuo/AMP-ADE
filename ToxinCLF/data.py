

import json
import os
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

AA20 = set("ACDEFGHIKLMNPQRSTVWY")

_FILES = {
    "train_pos": "train_pos.csv",
    "train_neg": "train_neg.csv",
    "test_pos": "test_pos.csv",
    "test_neg": "test_neg.csv",
}


def clean_sequence(seq: str) -> str:
    
    return "".join(seq.split()).upper()


def _read_seq_file(path: str) -> List[str]:
    with open(path) as f:
        return [line.strip() for line in f
                if line.strip() and not line.startswith(">")]


def load_toxic_dataset(data_dir: str
                       ) -> Tuple[List[str], List[int], List[str], List[int], Dict]:
    
    report: Dict = {"kept": {}, "dropped": {}, "total_input": {}}
    raw = {tag: _read_seq_file(os.path.join(data_dir, fname))
           for tag, fname in _FILES.items()}

    def _clean(tag: str) -> List[str]:
        kept, dropped = [], 0
        for s in raw[tag]:
            c = clean_sequence(s)
            if len(c) >= 3 and set(c) <= AA20:
                kept.append(c)
            else:
                dropped += 1
        report["total_input"][tag] = len(raw[tag])
        report["kept"][tag] = len(kept)
        report["dropped"][tag] = dropped
        return kept

    train_seqs = _clean("train_pos") + _clean("train_neg")
    train_labels = [1] * report["kept"]["train_pos"] + [0] * report["kept"]["train_neg"]
    test_seqs = _clean("test_pos") + _clean("test_neg")
    test_labels = [1] * report["kept"]["test_pos"] + [0] * report["kept"]["test_neg"]

    def _dedup(seqs: List[str], labels: List[int]):
        seen, out_s, out_l = set(), [], []
        for s, lab in zip(seqs, labels):
            if s not in seen:
                seen.add(s)
                out_s.append(s)
                out_l.append(lab)
        return out_s, out_l

    train_seqs, train_labels = _dedup(train_seqs, train_labels)
    test_seqs, test_labels = _dedup(test_seqs, test_labels)
    report["after_dedup"] = {"train": len(train_seqs), "test": len(test_seqs)}
    return train_seqs, train_labels, test_seqs, test_labels, report


def save_report(report: Dict, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)


def stratified_split(labels: Sequence[int], val_frac: float, seed: int
                     ) -> Tuple[np.ndarray, np.ndarray]:
    
    idx = np.arange(len(labels))
    tr, va = train_test_split(idx, test_size=val_frac, random_state=seed,
                              stratify=np.asarray(labels))
    return np.asarray(tr), np.asarray(va)


def balanced_limit(seqs: List[str], labels: List[int], limit: int
                   ) -> Tuple[List[str], List[int]]:
    
    if not limit:
        return seqs, labels
    half = limit // 2
    pos = [i for i, lab in enumerate(labels) if lab == 1][:half]
    neg = [i for i, lab in enumerate(labels) if lab == 0][:half]
    idx = pos + neg
    return [seqs[i] for i in idx], [labels[i] for i in idx]


class ToxinDataset(Dataset):
    

    def __init__(self, hand: np.ndarray, seq_idx: np.ndarray,
                 esm_tok: np.ndarray, esm_mask: np.ndarray,
                 labels: Sequence[int]):
        self.hand = torch.as_tensor(np.asarray(hand), dtype=torch.float32)
        self.seq_idx = torch.as_tensor(np.asarray(seq_idx), dtype=torch.long)
        self.esm_tok = torch.as_tensor(np.asarray(esm_tok), dtype=torch.float16)
        self.esm_mask = torch.as_tensor(np.asarray(esm_mask), dtype=torch.bool)
        self.y = torch.as_tensor(np.asarray(labels), dtype=torch.float32)

    def __len__(self) -> int:
        return self.y.shape[0]

    def __getitem__(self, i: int):
        return (self.hand[i], self.seq_idx[i], self.esm_tok[i],
                self.esm_mask[i], self.y[i])