

from __future__ import annotations

from functools import lru_cache
from typing import Iterable, List, Sequence, Tuple

import Levenshtein


@lru_cache(maxsize=500_000)
def ned(a: str, b: str) -> float:
    
    if a == b:
        return 0.0
    denom = max(len(a), len(b), 1)
    return Levenshtein.distance(a, b) / denom


def nearest(seq: str, candidates: Sequence[str]) -> Tuple[int, float]:
    
    best_i, best_d = -1, float("inf")
    for i, cand in enumerate(candidates):
        d = ned(seq, cand)
        if d < best_d:
            best_i, best_d = i, d
    return best_i, best_d


def within(seq: str, centers: Iterable[str], radius: float) -> bool:
    
    return any(ned(seq, c) <= radius for c in centers)


def pairwise_distances(seqs: Sequence[str]) -> List[List[float]]:
    
    n = len(seqs)
    mat: List[List[float]] = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            d = ned(seqs[i], seqs[j])
            mat[i][j] = mat[j][i] = d
    return mat