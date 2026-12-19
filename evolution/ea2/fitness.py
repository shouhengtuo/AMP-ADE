

from __future__ import annotations

from typing import Dict, Sequence

from .genome import Individual


def terms(ind: Individual, proxies: Sequence[str]) -> Dict[str, float]:
    
    out: Dict[str, float] = {}
    for key in proxies:
        if key == "toxin":
            out[key] = 1.0 - ind.score("toxin", 1.0)
        elif key == "hemo":
            out[key] = 1.0 - ind.score("hemo", 1.0)
        elif key == "activity":
            out[key] = ind.score("activity", 0.0)
        elif key == "agent":
            
            out[key] = ind.score("agent", 0.5)
    return out


def fitness(ind: Individual, proxies: Sequence[str],
            weights: Dict[str, float]) -> float:
    
    parts = terms(ind, proxies)
    total = 0.0
    wsum = 0.0
    for key, value in parts.items():
        w = float(weights.get(key, 1.0))
        total += w * value
        wsum += w
    return total / wsum if wsum > 0 else 0.0


def assign_fitness(inds, proxies: Sequence[str],
                   weights: Dict[str, float]) -> None:
    
    for ind in inds:
        ind.fitness = fitness(ind, proxies, weights)


def describe(proxies: Sequence[str]) -> str:
    parts = []
    for key in proxies:
        if key == "toxin":
            parts.append("1-toxin")
        elif key == "hemo":
            parts.append("1-hemo")
        else:
            parts.append(key)
    return " + ".join(parts)