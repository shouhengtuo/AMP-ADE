

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

from .distance import ned

AA20 = set("ACDEFGHIKLMNPQRSTVWY")

KD = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5,
    "Q": -3.5, "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5,
    "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6,
    "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}
EISENBERG = {
    "A": 0.62, "R": -2.53, "N": -0.78, "D": -0.90, "C": 0.29,
    "Q": -0.85, "E": -0.74, "G": 0.48, "H": -0.40, "I": 1.38,
    "L": 1.06, "K": -1.50, "M": 0.64, "F": 1.19, "P": 0.12,
    "S": -0.18, "T": -0.05, "W": 0.81, "Y": 0.26, "V": 1.08,
}
CHARGE = {"K": 1.0, "R": 1.0, "H": 0.1, "D": -1.0, "E": -1.0}

PHYCHEM_KEYS = ("length", "net_charge", "charge_density", "gravy",
                "hydro_moment", "aromatic", "proline", "glycine")


def phychem(seq: str) -> Dict[str, float]:
    
    n = max(len(seq), 1)
    charge = sum(CHARGE.get(a, 0.0) for a in seq)
    
    win = min(11, len(seq)) or 1
    best = 0.0
    for start in range(0, max(1, len(seq) - win + 1)):
        hc = hs = 0.0
        for k in range(win):
            h = EISENBERG.get(seq[start + k], 0.0)
            ang = math.radians(100.0 * k)
            hc += h * math.cos(ang)
            hs += h * math.sin(ang)
        best = max(best, math.hypot(hc, hs) / win)
    return {
        "length": float(len(seq)),
        "net_charge": charge,
        "charge_density": charge / n,
        "gravy": sum(KD.get(a, 0.0) for a in seq) / n,
        "hydro_moment": best,
        "aromatic": sum(1 for a in seq if a in "FYW") / n,
        "proline": seq.count("P") / n,
        "glycine": seq.count("G") / n,
    }


def is_valid(seq: str) -> bool:
    return bool(seq) and len(seq) >= 3 and set(seq) <= AA20


def filter_physchem(seqs: Sequence[str],
                    ranges: Optional[Dict[str, Tuple[float, float]]]
                    ) -> Tuple[List[str], List[str]]:
    
    seqs = list(dict.fromkeys(seqs))
    if not ranges:
        return seqs, []
    passed, rejected = [], []
    for seq in seqs:
        feats = phychem(seq)
        bad = [f"{k}={feats[k]:.2f}∉[{lo},{hi}]"
               for k, (lo, hi) in ranges.items()
               if not (lo <= feats[k] <= hi)]
        if bad:
            rejected.append(f"{seq}  " + "; ".join(bad))
        else:
            passed.append(seq)
    return passed, rejected


def filter_ned(seqs: Sequence[str], reference: Optional[str],
               threshold: Optional[float]) -> Tuple[List[str], List[str]]:
    
    seqs = list(dict.fromkeys(seqs))
    if not reference or threshold is None:
        return seqs, []
    passed, rejected = [], []
    for seq in seqs:
        d = ned(seq, reference)
        if d <= threshold:
            passed.append(seq)
        else:
            rejected.append(f"{seq}  nED={d:.3f}>{threshold:.3f}")
    return passed, rejected