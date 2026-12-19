

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Dict, Iterable, Iterator, List, Optional


@dataclass
class Individual:
    

    seq: str
    scores: Dict[str, float] = field(default_factory=dict)
    origin: str = "unknown"
    gen: int = 0
    fitness: float = 0.0

    def score(self, key: str, default: float = 0.0) -> float:
        return float(self.scores.get(key, default))

    def to_state(self) -> Dict:
        return {"seq": self.seq, "scores": dict(self.scores),
                "origin": self.origin, "gen": self.gen,
                "fitness": self.fitness}

    @classmethod
    def from_state(cls, state: Dict) -> "Individual":
        return cls(seq=state["seq"], scores=dict(state.get("scores", {})),
                   origin=state.get("origin", "unknown"),
                   gen=int(state.get("gen", 0)),
                   fitness=float(state.get("fitness", 0.0)))


class Species:
    

    def __init__(self, sid: int, born_gen: int = 0,
                 protected_until: int = 0):
        self.sid = sid
        self.born_gen = born_gen
        self.protected_until = protected_until
        self._members: "OrderedDict[str, Individual]" = OrderedDict()

    
    def add(self, ind: Individual) -> bool:
        if ind.seq in self._members:
            old = self._members[ind.seq]
            if ind.fitness > old.fitness:
                self._members[ind.seq] = ind
            return False
        self._members[ind.seq] = ind
        return True

    def extend(self, inds: Iterable[Individual]) -> "Species":
        for ind in inds:
            self.add(ind)
        return self

    def trim(self, capacity: int) -> int:
        
        if len(self._members) <= capacity:
            return 0
        ordered = sorted(self._members.values(),
                         key=lambda x: (-x.fitness, x.seq))
        keep = ordered[:capacity]
        self._members = OrderedDict((ind.seq, ind) for ind in keep)
        return len(ordered) - capacity

    
    def best(self) -> Optional[Individual]:
        if not self._members:
            return None
        return max(self._members.values(),
                   key=lambda x: (x.fitness, x.seq))

    def worst(self) -> Optional[Individual]:
        if not self._members:
            return None
        return min(self._members.values(),
                   key=lambda x: (x.fitness, x.seq))

    def mean_fitness(self) -> float:
        if not self._members:
            return 0.0
        return sum(i.fitness for i in self._members.values()) / len(self._members)

    def random_member(self, rng) -> Optional[Individual]:
        if not self._members:
            return None
        return self._members[rng.choice(list(self._members.keys()))]

    def ranked_member(self, rng, decay: float = 0.7) -> Optional[Individual]:
        
        if not self._members:
            return None
        if len(self._members) == 1:
            return next(iter(self._members.values()))
        ordered = sorted(self._members.values(),
                         key=lambda x: (-x.fitness, x.seq))
        weights = [float(decay) ** r for r in range(len(ordered))]
        return rng.choices(ordered, weights=weights, k=1)[0]

    def random_last_gen(self, rng) -> Optional[Individual]:
        
        if not self._members:
            return None
        newest = max(ind.gen for ind in self._members.values())
        pool = [ind for ind in self._members.values() if ind.gen == newest]
        return rng.choice(pool)

    def __iter__(self) -> Iterator[Individual]:
        return iter(self._members.values())

    def __len__(self) -> int:
        return len(self._members)

    def __contains__(self, seq: str) -> bool:
        return seq in self._members

    @property
    def seqs(self) -> List[str]:
        return list(self._members.keys())

    @property
    def members(self) -> List[Individual]:
        return list(self._members.values())

    
    def to_state(self) -> Dict:
        return {"sid": self.sid, "born_gen": self.born_gen,
                "protected_until": self.protected_until,
                "members": [i.to_state() for i in self._members.values()]}

    @classmethod
    def from_state(cls, state: Dict) -> "Species":
        sp = cls(int(state["sid"]), int(state.get("born_gen", 0)),
                 int(state.get("protected_until", 0)))
        for item in state.get("members", []):
            sp.add(Individual.from_state(item))
        return sp


def dedup_individuals(inds: Iterable[Individual]) -> List[Individual]:
    
    best: Dict[str, Individual] = {}
    for ind in inds:
        old = best.get(ind.seq)
        if old is None or ind.fitness > old.fitness:
            best[ind.seq] = ind
    return list(best.values())