

import csv
import json
import os
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

AA20 = set("ACDEFGHIKLMNPQRSTVWY")

_FILES = {"train": "train.csv", "test": "test.csv"}


def clean_sequence(seq: str) -> str:
    
    return "".join(seq.split()).upper()


def _read_labeled_file(path: str) -> Tuple[List[str], List[int]]:
    
    seqs: List[str] = []
    labels: List[int] = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            seq = clean_sequence(row.get("SEQUENCE") or "")
            label = str(row.get("label", "")).strip()
            if label not in ("0", "1"):
                continue
            seqs.append(seq)
            labels.append(int(label))
    return seqs, labels


def load_hemo_dataset(data_dir: str
                      ) -> Tuple[List[str], List[int], List[str], List[int], Dict]:
    
    report: Dict = {"kept": {}, "dropped": {}, "total_input": {},
                    "after_dedup": {}, "label_counts": {}}
    cleaned: Dict[str, Tuple[List[str], List[int]]] = {}

    for tag, fname in _FILES.items():
        path = os.path.join(data_dir, fname)
        raw_seqs, raw_labels = _read_labeled_file(path)
        kept_seqs, kept_labels = [], []
        dropped = 0
        for seq, label in zip(raw_seqs, raw_labels):
            if len(seq) >= 3 and set(seq) <= AA20:
                kept_seqs.append(seq)
                kept_labels.append(label)
            else:
                dropped += 1

        
        seen, out_seqs, out_labels = set(), [], []
        for seq, label in zip(kept_seqs, kept_labels):
            if seq not in seen:
                seen.add(seq)
                out_seqs.append(seq)
                out_labels.append(label)

        report["total_input"][tag] = len(raw_seqs)
        report["kept"][tag] = len(kept_seqs)
        report["dropped"][tag] = dropped
        report["after_dedup"][tag] = len(out_seqs)
        report["label_counts"][tag] = {
            "pos": int(sum(out_labels)),
            "neg": int(len(out_labels) - sum(out_labels)),
        }
        cleaned[tag] = (out_seqs, out_labels)

    train_seqs, train_labels = cleaned["train"]
    test_seqs, test_labels = cleaned["test"]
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


class HemoDataset(Dataset):
    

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