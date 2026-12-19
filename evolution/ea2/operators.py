

from __future__ import annotations

import random
from typing import List, Optional, Tuple

AA20 = set("ACDEFGHIKLMNPQRSTVWY")

KD = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5,
    "Q": -3.5, "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5,
    "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6,
    "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}
CHARGE = {"K": 1.0, "R": 1.0, "H": 0.1, "D": -1.0, "E": -1.0}





def _longest_common_substring(a: str, b: str,
                              used_a: set, used_b: set,
                              min_len: int = 2) -> Optional[Tuple[int, int, int]]:
    
    n, m = len(a), len(b)
    best = (0, -1, -1)
    prev = [0] * (m + 1)
    for i in range(1, n + 1):
        cur = [0] * (m + 1)
        ai = i - 1
        if ai in used_a:
            prev = cur
            continue
        for j in range(1, m + 1):
            bj = j - 1
            if bj in used_b or a[ai] != b[bj]:
                continue
            cur[j] = prev[j - 1] + 1
            if cur[j] > best[0]:
                best = (cur[j], ai - cur[j] + 1, bj - cur[j] + 1)
        prev = cur
    if best[0] < min_len:
        return None
    return best


def _conserved_blocks(a: str, b: str, min_len: int = 2,
                      max_blocks: int = 8) -> List[Tuple[int, int, int]]:
    
    used_a: set = set()
    used_b: set = set()
    blocks: List[Tuple[int, int, int]] = []
    while len(blocks) < max_blocks:
        found = _longest_common_substring(a, b, used_a, used_b, min_len)
        if found is None:
            break
        length, i, j = found
        blocks.append((i, j, length))
        used_a.update(range(i, i + length))
        used_b.update(range(j, j + length))
    blocks.sort(key=lambda x: x[0])
    return blocks





def _trim(seq: str, lo: int, hi: int) -> str:
    if len(seq) > hi:
        seq = seq[:hi]
    return seq


def crossover_blocks(p1: str, p2: str, min_len: int = 2) -> Optional[str]:
    
    if len(p1) < 4 or len(p2) < 4:
        return None
    blocks = _conserved_blocks(p1, p2, min_len=min_len)
    if not blocks:
        return None

    parts: List[str] = []
    prev1 = prev2 = 0
    use_p1 = True
    for i, j, length in blocks:
        var1, var2 = i - prev1, j - prev2
        take = min(var1, var2)
        if take > 0:
            parts.append((p1 if use_p1 else p2)[prev1 if use_p1 else prev2:
                                                 (prev1 if use_p1 else prev2) + take])
        parts.append(p1[i:i + length])
        prev1, prev2 = i + length, j + length
        use_p1 = not use_p1

    
    tail1, tail2 = p1[prev1:], p2[prev2:]
    parts.append(tail1 if len(tail1) <= len(tail2) else tail2)
    child = "".join(parts)
    return child if child != p1 and child != p2 else None


def crossover_point(p1: str, p2: str, rng: random.Random) -> Optional[str]:
    
    if len(p1) < 3 or len(p2) < 3:
        return None
    cut1 = rng.randint(1, len(p1) - 1)
    cut2 = rng.randint(1, len(p2) - 1)
    child = p1[:cut1] + p2[cut2:]
    return child if child != p1 and child != p2 else None


def crossover(p1: str, p2: str, rng: random.Random,
              min_size: int = 8, max_size: int = 40) -> Optional[str]:
    
    child = crossover_blocks(p1, p2)
    if child is None:
        child = crossover_point(p1, p2, rng)
    if child is None:
        return None
    child = _trim(child, min_size, max_size)
    if len(child) < min_size or not set(child) <= AA20:
        return None
    return child





def charge_profile(seq: str, window: int = 3) -> List[float]:
    prof = []
    half = window // 2
    for i in range(len(seq)):
        lo, hi = max(0, i - half), min(len(seq), i + half + 1)
        prof.append(sum(CHARGE.get(a, 0.0) for a in seq[lo:hi]) / (hi - lo))
    return prof


def gravy(seq: str) -> float:
    return sum(KD.get(a, 0.0) for a in seq) / max(len(seq), 1)
