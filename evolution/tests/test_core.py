#!/usr/bin/env python3


from __future__ import annotations

import os
import random
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from ea2.config import Config
from ea2.distance import ned, pairwise_distances
from ea2.fitness import fitness
from ea2.genome import Individual, Species, dedup_individuals
from ea2.operators import crossover


def _ind(seq: str, fit: float) -> Individual:
    return Individual(seq=seq, fitness=fit)


def test_ned():
    assert ned("AAAA", "AAAA") == 0.0
    assert abs(ned("AAAA", "AAAT") - 0.25) < 1e-9
    assert abs(ned("AAAA", "CCCC") - 1.0) < 1e-9
    assert ned("AAAA", "AAAT") == ned("AAAT", "AAAA")


def test_pairwise():
    mat = pairwise_distances(["AAAA", "AAAT", "CCCC"])
    assert mat[0][0] == 0 and mat[0][1] == mat[1][0]
    assert mat[0][2] == 1.0


def test_fitness():
    ind = Individual(seq="AAAA", scores={"toxin": 0.1, "hemo": 0.2,
                                         "activity": 0.9})
    f = fitness(ind, ["toxin", "hemo", "activity"],
                {"toxin": 1, "hemo": 1, "activity": 1})
    assert abs(f - (0.9 + 0.8 + 0.9) / 3) < 1e-9
    
    f2 = fitness(ind, ["toxin", "hemo"], {"toxin": 1, "hemo": 1})
    assert abs(f2 - (0.9 + 0.8) / 2) < 1e-9


def test_species():
    sp = Species(0)
    sp.extend([_ind("AAAA", 0.1), _ind("CCCC", 0.9), _ind("GGGG", 0.5)])
    assert sp.best().seq == "CCCC"
    assert len(sp) == 3
    sp.trim(2)
    assert len(sp) == 2 and sp.best().seq == "CCCC"
    
    sp.add(_ind("CCCC", 0.95))
    assert len(sp) == 2
    assert sp.best().fitness == 0.95


def test_crossover():
    rng = random.Random(0)
    a = "KKLLKKLLKKLLKKLL"
    b = "KKLLAALLKKLLAALL"
    child = crossover(a, b, rng)
    assert child is None or (8 <= len(child) <= 40)
    if child:
        assert set(child) <= set("ACDEFGHIKLMNPQRSTVWY")


def test_config():
    cfg = Config(generations=10)
    assert cfg.n_children == cfg.species_capacity
    assert cfg.cull_count(20) == 2
    assert cfg.cull_count(5) == 1
    assert cfg.cull_count(1) == 0
    w = cfg.normalized_weights()
    assert abs(sum(w.values()) - 1.0) < 1e-9


def test_cfg_schedule():
    cfg = Config(generations=20, diffusion_cfg_start=0.8,
                 diffusion_cfg_end=1.2, diffusion_cfg_new_species=0.6,
                 diffusion_cfg_warmup_frac=0.5,
                 child_ned_start=0.55, child_ned_end=0.40,
                 stagnation_patience=3, diffusion_cfg_stagnation_step=0.1,
                 diffusion_cfg_max=1.5)
    
    assert abs(cfg.cfg_progress(1) - 0.0) < 1e-9
    assert abs(cfg.cfg_progress(10) - 1.0) < 1e-9
    assert abs(cfg.cfg_progress(20) - 1.0) < 1e-9
    assert abs(cfg.cfg_d1(1) - 0.8) < 1e-9
    assert abs(cfg.cfg_d1(10) - 1.2) < 1e-9
    assert abs(cfg.cfg_d2(1) - 0.6) < 1e-9
    assert abs(cfg.cfg_d2(20) - 0.6) < 1e-9
    assert abs(cfg.child_ned_at(1) - 0.55) < 1e-9
    assert abs(cfg.child_ned_at(10) - 0.40) < 1e-9
    
    assert abs(cfg.cfg_d1(20, stagnation=2) - 1.2) < 1e-9
    assert abs(cfg.cfg_d1(20, stagnation=3) - 1.3) < 1e-9
    assert abs(cfg.cfg_d1(20, stagnation=10) - 1.5) < 1e-9  

    
    fixed = Config(diffusion_cfg=1.0)
    assert fixed.cfg_d1(5) == 1.0 and fixed.cfg_d2(5) == 1.0


def test_dedup():
    inds = [_ind("AAAA", 0.1), _ind("AAAA", 0.9), _ind("CCCC", 0.5)]
    out = dedup_individuals(inds)
    assert len(out) == 2
    assert max(i.fitness for i in out if i.seq == "AAAA") == 0.9


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as exc:              
                failures += 1
                print(f"FAIL {name}: {exc}")
    sys.exit(1 if failures else 0)