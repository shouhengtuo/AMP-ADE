

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import hashlib
import os
from typing import Dict, List, Optional, Tuple

DEFAULT_PROXIES = ["toxin", "hemo", "activity"]
DEFAULT_WEIGHTS = {"toxin": 1.0, "hemo": 1.0, "activity": 1.0}
VALID_RESCORE = ("none", "toxin", "hemo", "activity", "both", "all")
VALID_D1_REFERENCE = ("best", "random", "last", "rank")


def _file_md5(path: str) -> str:
    
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class Config:
    

    
    
    pop_size: int = 100
    init_reference: Optional[str] = None
    
    
    init_fasta: Optional[str] = None
    phychem_range: Optional[Dict[str, Tuple[float, float]]] = None
    ned_threshold: Optional[float] = 0.25
    replenish_max_iter: int = 2

    
    
    
    d1_reference: str = "best"
    
    rank_decay: float = 0.7
    generations: int = 20
    
    species_capacity: int = 10
    
    children_per_species: Optional[int] = None
    
    child_ned_threshold: Optional[float] = None
    
    
    global_ned_reference: Optional[str] = None
    global_ned_threshold: Optional[float] = None
    
    cull_fraction: float = 0.10
    
    crossover_attempts_factor: int = 3
    
    new_species_protection: int = 1

    
    
    diffusion_cfg: Optional[float] = None
    
    diffusion_cfg_start: float = 0.80
    diffusion_cfg_end: float = 1.25
    
    diffusion_cfg_warmup_frac: float = 0.50
    
    diffusion_cfg_new_species: float = 0.60
    
    diffusion_cfg_d2_follow: bool = False
    
    diffusion_cfg_stagnation_step: float = 0.10
    diffusion_cfg_max: float = 1.50

    
    
    child_ned_start: float = 0.55
    child_ned_end: float = 0.40

    
    stagnation_patience: int = 3
    stagnation_eps: float = 1e-4

    
    active_proxies: List[str] = field(
        default_factory=lambda: list(DEFAULT_PROXIES))
    weights: Dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_WEIGHTS))

    
    device: str = "cuda"
    
    clf_seeds: Tuple[int, ...] = (0, 1, 2)
    
    cache_file: Optional[str] = "evaluator_cache.json"

    
    user_intent: Optional[str] = None
    llm_batch_size: int = 100
    llm_max_workers: int = 4
    llm_reasoning_effort: str = "high"

    
    
    
    agent_score: bool = False
    agent_score_weight: float = 1.0
    
    
    
    agent_fail_fast: int = 0
    api_key_file: Optional[str] = None
    
    
    agent_replay: Optional[str] = None
    
    population_dump: bool = False

    
    seed: int = 42
    checkpoint_every: int = 1
    final_rescore: str = "none"
    detail_level: str = "sample"          

    def __post_init__(self) -> None:
        if self.species_capacity <= 0:
            raise ValueError("species_capacity must be > 0")
        if self.pop_size <= 0:
            raise ValueError("pop_size must be > 0")
        if not 0.0 <= self.cull_fraction < 1.0:
            raise ValueError("cull_fraction must be in [0, 1)")
        if self.generations < 0:
            raise ValueError("generations must be >= 0")
        if self.final_rescore not in VALID_RESCORE:
            raise ValueError(f"final_rescore must be one of {VALID_RESCORE}")
        if not self.active_proxies:
            raise ValueError("active_proxies must not be empty")
        if self.agent_score:
            if not self.user_intent:
                raise ValueError("agent_score=True requires user_intent")
            if "agent" not in self.active_proxies:
                self.active_proxies = list(self.active_proxies) + ["agent"]
            self.weights.setdefault("agent", float(self.agent_score_weight))
            if float(self.weights["agent"]) <= 0:
                raise ValueError("weight(agent) must be > 0")
        if self.init_fasta:
            if not os.path.exists(self.init_fasta):
                raise FileNotFoundError(f"init_fasta not found: {self.init_fasta}")
            self._init_fasta_md5 = _file_md5(self.init_fasta)
        else:
            self._init_fasta_md5 = ""
        if self.d1_reference not in VALID_D1_REFERENCE:
            raise ValueError(
                f"d1_reference must be one of {VALID_D1_REFERENCE}")
        if not 0.0 < float(self.rank_decay) <= 1.0:
            raise ValueError("rank_decay must be in (0, 1]")
        for name in ("diffusion_cfg_start", "diffusion_cfg_end",
                     "diffusion_cfg_new_species", "diffusion_cfg_max",
                     "child_ned_start", "child_ned_end"):
            val = float(getattr(self, name))
            if not 0.0 <= val <= 6.0:
                raise ValueError(f"{name} must be in [0, 6]")
        if self.diffusion_cfg is not None and not 0.0 <= self.diffusion_cfg <= 6.0:
            raise ValueError("diffusion_cfg must be in [0, 6]")
        if not 0.0 < self.diffusion_cfg_warmup_frac <= 1.0:
            raise ValueError("diffusion_cfg_warmup_frac must be in (0, 1]")
        if self.global_ned_threshold is not None:
            if self.global_ned_reference is None:
                raise ValueError(
                    "global_ned_threshold requires "
                    "global_ned_reference")
            if not 0.0 <= self.global_ned_threshold <= 1.0:
                raise ValueError("global_ned_threshold must be in [0, 1]")

    
    @property
    def n_children(self) -> int:
        return int(self.children_per_species or self.species_capacity)

    
    def cfg_progress(self, gen: int) -> float:
        
        warm = max(1, int(round(self.generations
                                * self.diffusion_cfg_warmup_frac)))
        if warm <= 1:
            return 1.0
        
        return min(1.0, max(0.0, (gen - 1) / (warm - 1)))

    def cfg_d1(self, gen: int, stagnation: int = 0) -> float:
        
        if self.diffusion_cfg is not None:
            return float(self.diffusion_cfg)
        p = self.cfg_progress(gen)
        w = (self.diffusion_cfg_start
             + (self.diffusion_cfg_end - self.diffusion_cfg_start) * p)
        
        boost = max(0, stagnation - self.stagnation_patience + 1)
        w += self.diffusion_cfg_stagnation_step * boost
        return float(min(w, self.diffusion_cfg_max))

    def cfg_d2(self, gen: int = 0, stagnation: int = 0) -> float:
        
        if self.diffusion_cfg is not None:
            return float(self.diffusion_cfg)
        if self.diffusion_cfg_d2_follow:
            return self.cfg_d1(gen, stagnation)
        return float(self.diffusion_cfg_new_species)

    def child_ned_at(self, gen: int) -> float:
        
        if self.child_ned_threshold is not None:
            return float(self.child_ned_threshold)
        p = self.cfg_progress(gen)
        return float(self.child_ned_start
                     + (self.child_ned_end - self.child_ned_start) * p)

    def describe_cfg_schedule(self) -> str:
        if self.diffusion_cfg is not None:
            return f"fixed {self.diffusion_cfg:.2f} (schedule off)"
        d2 = ("follows D1 schedule" if self.diffusion_cfg_d2_follow
              else f"D2 fixed {self.diffusion_cfg_new_species:.2f}")
        return (f"D1 {self.diffusion_cfg_start:.2f}→"
                f"{self.diffusion_cfg_end:.2f} (first "
                f"{self.diffusion_cfg_warmup_frac * 100:.0f}% generations, "
                f"stagnation +{self.diffusion_cfg_stagnation_step:.2f}/step, "
                f"max {self.diffusion_cfg_max:.2f}); {d2}")

    def describe_child_ned(self) -> str:
        if self.child_ned_threshold is not None:
            return f"fixed {self.child_ned_threshold:.2f}"
        return (f"{self.child_ned_start:.2f}→{self.child_ned_end:.2f}"
                f" (tightens with generations)")

    def normalized_weights(self) -> Dict[str, float]:
        
        raw = {k: float(self.weights.get(k, 1.0))
               for k in self.active_proxies}
        total = sum(raw.values()) or 1.0
        return {k: v / total for k, v in raw.items()}

    def cull_count(self, n_species: int) -> int:
        
        if n_species <= 1 or self.cull_fraction <= 0.0:
            return 0
        k = max(1, int(round(self.cull_fraction * n_species)))
        return min(k, n_species - 1)

    def to_dict(self) -> Dict:
        return asdict(self)

    def fingerprint(self) -> str:
        
        import hashlib
        import json
        keys = ("pop_size", "generations", "species_capacity",
                "children_per_species", "child_ned_threshold",
                "child_ned_start", "child_ned_end",
                "cull_fraction", "active_proxies", "seed",
                "init_reference", "ned_threshold", "phychem_range",
                "weights", "user_intent", "agent_score",
                "agent_score_weight", "agent_fail_fast", "diffusion_cfg",
                "diffusion_cfg_start", "diffusion_cfg_end",
                "diffusion_cfg_new_species", "diffusion_cfg_warmup_frac",
                "diffusion_cfg_stagnation_step", "diffusion_cfg_max",
                "diffusion_cfg_d2_follow",
                "global_ned_reference", "global_ned_threshold",
                "stagnation_patience", "stagnation_eps")
        data = {k: getattr(self, k) for k in keys}
        
        data["init_fasta_md5"] = self._init_fasta_md5
        
        
        if self.d1_reference != "best":
            data["d1_reference"] = self.d1_reference
            data["rank_decay"] = float(self.rank_decay)
        data["agent_replay"] = self.agent_replay
        payload = json.dumps(data, sort_keys=True, ensure_ascii=False,
                             default=str)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]


@dataclass
class RunPaths:
    

    root: str

    @property
    def run_dir(self) -> str:
        return f"{self.root}/artifacts/run"

    @property
    def log_dir(self) -> str:
        return f"{self.root}/logs"

    @property
    def log_file(self) -> str:
        return f"{self.log_dir}/run.log"

    @property
    def trace_json(self) -> str:
        return f"{self.root}/results/trace.json"

    @property
    def summary_csv(self) -> str:
        return f"{self.root}/results/generations.csv"

    @property
    def checkpoint(self) -> str:
        return f"{self.root}/checkpoints/state.pkl"

    @property
    def final_dir(self) -> str:
        return f"{self.run_dir}/final"

    def ensure(self) -> None:
        import os
        for d in (self.run_dir, self.log_dir, f"{self.root}/results",
                  f"{self.root}/checkpoints", f"{self.root}/input",
                  f"{self.root}/artifacts"):
            os.makedirs(d, exist_ok=True)