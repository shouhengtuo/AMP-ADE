#!/usr/bin/env python3


from __future__ import annotations

import csv
import os
import random
import sys
import tempfile

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from ea2.config import Config, RunPaths
from ea2.loop import Evolution

AA = "ACDEFGHIKLMNPQRSTVWY"


class FakeGenerator:
    

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)
        self.calls = []

    def generate(self, n: int, reference=None, cfg_w=None):
        self.calls.append({"n": n, "reference": reference,
                           "cfg_w": cfg_w})
        out = []
        for _ in range(max(1, n)):
            if reference:
                chars = list(reference)
                for _ in range(max(1, len(chars) // 6)):
                    i = self.rng.randrange(len(chars))
                    chars[i] = self.rng.choice(AA)
                out.append("".join(chars))
            else:
                length = self.rng.randint(12, 25)
                out.append("".join(self.rng.choice(AA)
                                   for _ in range(length)))
        return list(dict.fromkeys(out))


class FakeEvaluator:
    

    def __init__(self):
        self._cache = {}
        self.calls = []

    def score(self, seqs):
        self.calls.append(list(seqs))
        for seq in seqs:
            if seq in self._cache:
                continue
            n = max(len(seq), 1)
            self._cache[seq] = {
                "toxin": seq.count("C") / n,
                "hemo": seq.count("W") / n,
                "activity": 1.0 - seq.count("H") / n,
            }
        return {s: dict(self._cache[s]) for s in seqs}

    @property
    def cache(self):
        return self._cache

    def load_cache_dict(self, data):
        self._cache.update(data)

    def load_cache(self):
        pass

    def save_cache(self):
        pass

    def close(self):
        pass


def _config(generations: int = 3, pop: int = 30) -> Config:
    return Config(
        pop_size=pop,
        generations=generations,
        species_capacity=5,
        children_per_species=4,   
        cull_fraction=0.25,
        crossover_attempts_factor=3,
        new_species_protection=1,
        diffusion_cfg_start=0.80,
        diffusion_cfg_end=1.20,
        diffusion_cfg_new_species=0.60,
        diffusion_cfg_warmup_frac=0.50,
        child_ned_start=0.55,
        child_ned_end=0.40,
        active_proxies=["toxin", "hemo", "activity"],
        device="cpu",
        seed=7,
        checkpoint_every=1,
        final_rescore="none",
        detail_level="summary",
    )


def test_full_run():
    with tempfile.TemporaryDirectory() as tmp:
        cfg = _config()
        paths = RunPaths(tmp)
        paths.ensure()
        gen = FakeGenerator(1)
        ev = FakeEvaluator()
        evo = Evolution(cfg, paths, generator=gen, evaluator=ev)
        evo.run()

        assert len(evo.species) >= 1
        
        assert len(evo.species) == evo.trace.data["init"]["islands"]
        assert all(len(sp) <= cfg.species_capacity for sp in evo.species)
        
        assert len(ev.calls) <= 2 * cfg.generations + 1
        assert os.path.exists(paths.trace_json)
        assert os.path.exists(paths.summary_csv)
        assert os.path.exists(paths.checkpoint)

        
        d1 = [c["cfg_w"] for c in gen.calls
              if c["reference"] is not None and c["n"] == cfg.n_children]
        d2 = [c["cfg_w"] for c in gen.calls
              if c["reference"] is not None
              and c["n"] == cfg.species_capacity]
        assert d1 and d2
        assert abs(min(d1) - 0.80) < 1e-9
        assert abs(max(d1) - 1.20) < 1e-9
        assert all(abs(x - 0.60) < 1e-9 for x in d2)

        gens = list(csv.DictReader(open(paths.summary_csv)))

        final_csv = os.path.join(paths.final_dir, "solutions.csv")
        assert os.path.exists(final_csv)
        rows = list(csv.DictReader(open(final_csv)))
        assert rows and "Sequence" in rows[0]

        assert len(gens) == cfg.generations
        assert int(gens[-1]["gen"]) == cfg.generations


def test_singleton_init():
    
    with tempfile.TemporaryDirectory() as tmp:
        cfg = _config(generations=1, pop=12)
        paths = RunPaths(tmp)
        paths.ensure()
        evo = Evolution(cfg, paths, generator=FakeGenerator(5),
                        evaluator=FakeEvaluator())
        evo.initialize()
        init = evo.trace.data["init"]
        assert init["islands"] == len(evo.species)
        assert init["population"] == len(evo.species)
        assert all(len(sp) == 1 for sp in evo.species)
        evo.evaluator.close()


def test_resume():
    with tempfile.TemporaryDirectory() as tmp:
        cfg = _config(generations=2)
        paths = RunPaths(tmp)
        paths.ensure()
        evo1 = Evolution(cfg, paths, generator=FakeGenerator(2),
                         evaluator=FakeEvaluator())
        evo1.run()
        gen_after_first = evo1.gen
        n_species = len(evo1.species)

        evo2 = Evolution(cfg, paths, generator=FakeGenerator(3),
                         evaluator=FakeEvaluator())
        evo2.run(resume_path=paths.checkpoint)
        assert evo2.gen == gen_after_first
        assert len(evo2.species) == n_species
        assert evo2.evaluator.cache  


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as exc:              
                failures += 1
                import traceback
                traceback.print_exc()
                print(f"FAIL {name}: {exc}")
    sys.exit(1 if failures else 0)