

import os
import sys
from typing import List, Tuple

import numpy as np




AA = "ACDEFGHIKLMNPQRSTVWY"
AA_IDX = {a: i for i, a in enumerate(AA)}
PAD_IDX = len(AA)                     

GROUPS = {
    "aliphatic": list("AILMV"),
    "aromatic": list("FWY"),
    "positive": list("KRH"),
    "negative": list("DE"),
    "polar": list("STNQ"),
    "sulfur": list("C"),
    "special": list("GP"),
}
GROUP_NAMES = list(GROUPS.keys())
AA_TO_GROUP = {a: g for g, aas in GROUPS.items() for a in aas}

HYDROPATHY = {
    'A': 1.8, 'R': -4.5, 'N': -3.5, 'D': -3.5, 'C': 2.5, 'Q': -3.5, 'E': -3.5,
    'G': -0.4, 'H': -3.2, 'I': 4.5, 'L': 3.8, 'K': -3.9, 'M': 1.9, 'F': 2.8,
    'P': -1.6, 'S': -0.8, 'T': -0.7, 'W': -0.9, 'Y': -1.3, 'V': 4.2,
}
CHARGE = {'R': 1.0, 'K': 1.0, 'H': 0.1, 'D': -1.0, 'E': -1.0}
VOLUME = {
    'A': 88.6, 'R': 173.4, 'N': 114.1, 'D': 111.1, 'C': 108.5, 'Q': 143.8,
    'E': 138.4, 'G': 60.1, 'H': 153.2, 'I': 166.7, 'L': 166.7, 'K': 168.6,
    'M': 162.9, 'F': 189.9, 'P': 112.7, 'S': 89.0, 'T': 116.1, 'W': 227.8,
    'Y': 193.6, 'V': 140.0,
}
AROMATIC = set("FWY")
HYDROPHOBIC = set("AILMVFWY")

PHYSCHEM_KEYS = ["length", "net_charge", "charge_density", "gravy",
                 "hydro_moment", "aromatic", "proline", "glycine"]
TERMINAL_WINDOW = 5


def _zscore(values: dict) -> dict:
    arr = np.array([values.get(a, 0.0) for a in AA], dtype=np.float64)
    mu, sd = arr.mean(), arr.std() or 1.0
    return {a: float((values.get(a, 0.0) - mu) / sd) for a in AA}


PSEAAC_PROPS = [_zscore(HYDROPATHY), _zscore(CHARGE), _zscore(VOLUME)]





def aac(seq: str) -> np.ndarray:
    
    v = np.zeros(len(AA), dtype=np.float32)
    if not seq:
        return v
    for a in seq:
        i = AA_IDX.get(a)
        if i is not None:
            v[i] += 1.0
    return v / len(seq)


def grouped_composition(seq: str) -> np.ndarray:
    
    v = np.zeros(len(GROUP_NAMES), dtype=np.float32)
    if not seq:
        return v
    g_idx = {g: i for i, g in enumerate(GROUP_NAMES)}
    for a in seq:
        g = AA_TO_GROUP.get(a)
        if g is not None:
            v[g_idx[g]] += 1.0
    return v / len(seq)


def dpc(seq: str) -> np.ndarray:
    
    d = len(AA)
    v = np.zeros(d * d, dtype=np.float32)
    if len(seq) < 2:
        return v
    for i in range(len(seq) - 1):
        a, b = AA_IDX.get(seq[i]), AA_IDX.get(seq[i + 1])
        if a is not None and b is not None:
            v[a * d + b] += 1.0
    return v / (len(seq) - 1)


def autocorrelation(seq: str, n_lags: int) -> np.ndarray:
    
    n = len(seq)
    out = np.zeros(3 * n_lags, dtype=np.float32)
    if n == 0:
        return out
    props = np.zeros((3, n), dtype=np.float64)
    for p, scale in enumerate(PSEAAC_PROPS):
        props[p] = [scale.get(a, 0.0) for a in seq]
    for p in range(3):
        for d in range(1, n_lags + 1):
            if d < n:
                out[p * n_lags + d - 1] = float(
                    np.mean(props[p, :n - d] * props[p, d:]))
    return out


def physchem_features(seq: str) -> np.ndarray:
    
    proj_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    added = proj_root not in sys.path
    if added:
        sys.path.insert(0, proj_root)
    try:
        from Diffusion.preprocessing.phychem import compute_phychem_features
        feats = compute_phychem_features(seq)
    finally:
        if added:
            sys.path.remove(proj_root)
    return np.array([feats[k] for k in PHYSCHEM_KEYS], dtype=np.float32)


def _terminal_stats(window: str) -> List[float]:
    if not window:
        return [0.0] * 6
    n = len(window)
    return [
        float(np.mean([HYDROPATHY.get(a, 0.0) for a in window])),
        float(np.mean([CHARGE.get(a, 0.0) for a in window])),
        sum(1 for a in window if a in HYDROPHOBIC) / n,
        sum(1 for a in window if a in AROMATIC) / n,
        sum(1 for a in window if a in "GP") / n,
        float(n),
    ]


def terminal_features(seq: str) -> np.ndarray:
    
    n = len(seq)
    if n == 0:
        return np.zeros(12, dtype=np.float32)
    k = min(TERMINAL_WINDOW, n)
    c_term = seq[-k:] if n > k else ""
    return np.array(_terminal_stats(seq[:k]) + _terminal_stats(c_term),
                    dtype=np.float32)





_BLOCK_DIMS = {
    "aac": 20,
    "grouped": 7,
    "dpc": 400,
    "physchem": len(PHYSCHEM_KEYS),
    "terminal": 12,
}


class FeatureBuilder:
    

    def __init__(self, cfg):
        self.cfg = cfg
        self.active: List[Tuple[str, int]] = []
        if cfg.use_aac:
            self.active.append(("aac", _BLOCK_DIMS["aac"]))
        if cfg.use_grouped:
            self.active.append(("grouped", _BLOCK_DIMS["grouped"]))
        if cfg.use_dpc:
            self.active.append(("dpc", _BLOCK_DIMS["dpc"]))
        if cfg.use_pseaac:
            self.active.append(("pseaac", 3 * cfg.pseaac_lags))
        if cfg.use_physchem:
            self.active.append(("physchem", _BLOCK_DIMS["physchem"]))
        if cfg.use_terminal:
            self.active.append(("terminal", _BLOCK_DIMS["terminal"]))
        self._fns = {
            "aac": aac,
            "grouped": grouped_composition,
            "dpc": dpc,
            "pseaac": lambda s: autocorrelation(s, cfg.pseaac_lags),
            "physchem": physchem_features,
            "terminal": terminal_features,
        }

    @property
    def dim(self) -> int:
        return sum(d for _, d in self.active)

    @property
    def block_names(self) -> List[str]:
        return [n for n, _ in self.active]

    def spec(self) -> str:
        
        return "|".join([f"{n}:{d}" for n, d in self.active])

    def transform(self, seq: str) -> np.ndarray:
        if not self.active:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate([self._fns[n](seq) for n, _ in self.active])

    def transform_many(self, seqs: List[str]) -> np.ndarray:
        if not self.active:
            return np.zeros((len(seqs), 0), dtype=np.float32)
        return np.stack([self.transform(s) for s in seqs]).astype(np.float32)


def encode_sequences(seqs: List[str], max_len: int) -> np.ndarray:
    
    out = np.full((len(seqs), max_len), PAD_IDX, dtype=np.int64)
    for i, s in enumerate(seqs):
        for j, a in enumerate(s[:max_len]):
            out[i, j] = AA_IDX.get(a, PAD_IDX)
    return out