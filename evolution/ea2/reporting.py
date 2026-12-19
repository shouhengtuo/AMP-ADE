

from __future__ import annotations

import csv
import json
import logging
import os
import sys
from typing import Dict, List, Optional, Sequence

from .genome import Individual, Species

log = logging.getLogger("ea2")





def setup_logger(log_file: str, level: str = "INFO") -> logging.Logger:
    
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    root = logging.getLogger("ea2")
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    if not any(getattr(h, "_ea2_file", False) for h in root.handlers):
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(logging.Formatter(
            "%(asctime)s | %(levelname)s | %(message)s"))
        fh._ea2_file = True
        root.addHandler(fh)
    if not any(getattr(h, "_ea2_stream", False) for h in root.handlers):
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(logging.Formatter("%(message)s"))
        sh._ea2_stream = True
        root.addHandler(sh)
    root.propagate = False
    return root


def banner(cfg, paths) -> None:
    w = cfg.normalized_weights()
    log.info("=" * 68)
    log.info("AMP fixed-island evolution (EA v2)")
    log.info("  Initial population: DAMP pop=%d | phychem=%s | nED=%s | Agent=%s",
             cfg.pop_size,
             "on" if cfg.phychem_range else "off",
             f"≤{cfg.ned_threshold:g}" if (cfg.init_reference
                                           and cfg.ned_threshold is not None)
             else "off",
             "on" if cfg.user_intent else "off")
    log.info("  Island model: one island per initial sequence | N=%d | M=%d | generations=%d",
             cfg.species_capacity, cfg.n_children, cfg.generations)
    d1_label = {"best": "island best",
                "random": "random island member",
                "last": "random new member from last gen",
                "rank": f"rank-weighted random (p={cfg.rank_decay:g})"}.get(
                    cfg.d1_reference, cfg.d1_reference)
    log.info("  D1 reference: %s", d1_label)
    log.info("  Diffusion CFG: %s", cfg.describe_cfg_schedule())
    log.info("  Child nED: %s", cfg.describe_child_ned())
    log.info("  Cull: %.0f%%/gen | crossover attempts=%dx | new-island protection=%d gen",
             cfg.cull_fraction * 100, cfg.crossover_attempts_factor,
             cfg.new_species_protection)
    log.info("  Fitness: %s | weights: %s", " + ".join(cfg.active_proxies),
             "; ".join(f"{k}={v:.3f}" for k, v in w.items()))
    log.info("  Output dir: %s", paths.root)
    log.info("=" * 68)


def log_distribution(individuals: Sequence[Individual], label: str) -> None:
    if not individuals:
        log.info("  %s: empty", label)
        return
    vals = sorted(i.fitness for i in individuals)
    n = len(vals)

    def q(p):
        return vals[min(n - 1, int(p * (n - 1)))]

    log.info("  %s: n=%d fitness min=%.4f p25=%.4f median=%.4f "
             "p75=%.4f max=%.4f", label, n, vals[0], q(0.25), q(0.5),
             q(0.75), vals[-1])





class TraceRecorder:
    def __init__(self, cfg):
        self.data: Dict = {
            "version": 3,
            "config": cfg.to_dict(),
            "config_fingerprint": cfg.fingerprint(),
            "init": None,
            "generations": [],
            "final": None,
        }

    def record_init(self, species: Sequence[Species], islands: int,
                    population: int) -> None:
        self.data["init"] = {
            "population": population,
            "islands": islands,
            "species": len(species),
            "detail": [_species_brief(sp) for sp in species],
        }

    def record_generation(self, gen: int, species: Sequence[Species],
                          culled: int, created: int,
                          cfg_d1: float = 0.0, cfg_d2: float = 0.0,
                          child_ned: float = 0.0,
                          stagnation: int = 0) -> None:
        all_members = [i for sp in species for i in sp]
        self.data["generations"].append({
            "gen": gen,
            "species": len(species),
            "population": len(all_members),
            "best_fitness": max((i.fitness for i in all_members), default=0.0),
            "mean_fitness": (sum(i.fitness for i in all_members)
                             / len(all_members)) if all_members else 0.0,
            "culled": culled,
            "created": created,
            "cfg_d1": round(float(cfg_d1), 4),
            "cfg_d2": round(float(cfg_d2), 4),
            "child_ned": round(float(child_ned), 4),
            "stagnation": int(stagnation),
            "detail": [_species_brief(sp) for sp in species],
        })

    def record_final(self, species: Sequence[Species],
                     population: int) -> None:
        members = [i for sp in species for i in sp]
        self.data["final"] = {
            "species": len(species),
            "population": population,
            "best_fitness": max((i.fitness for i in members), default=0.0),
        }

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.data, f, ensure_ascii=False, indent=2,
                      sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)


def _species_brief(sp: Species) -> Dict:
    best = sp.best()
    return {"sid": sp.sid, "n": len(sp),
            "best_fitness": best.fitness if best else 0.0,
            "mean_fitness": sp.mean_fitness(),
            "best_seq": best.seq if best else ""}





_GEN_HEADER = ["gen", "species", "population", "best_fitness",
               "mean_fitness", "culled", "created",
               "cfg_d1", "cfg_d2", "child_ned", "stagnation"]


def write_generation_row(path: str, row: Dict, append: bool = True) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    exists = os.path.exists(path) and os.path.getsize(path) > 0
    mode = "a" if (append and exists) else "w"
    with open(path, mode, newline="") as f:
        w = csv.DictWriter(f, fieldnames=_GEN_HEADER)
        if mode == "w":
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in _GEN_HEADER})
        f.flush()
        os.fsync(f.fileno())





def _ordered_members(species: Sequence[Species]) -> List[Individual]:
    seen: Dict[str, Individual] = {}
    for sp in species:
        for ind in sp:
            old = seen.get(ind.seq)
            if old is None or ind.fitness > old.fitness:
                seen[ind.seq] = ind
    return sorted(seen.values(), key=lambda x: (-x.fitness, x.seq))


def write_final_csv(species: Sequence[Species], out_dir: str,
                    active: Sequence[str],
                    extra: Optional[Dict[str, Dict[str, float]]] = None
                    ) -> str:
    extra = extra or {}
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "solutions.csv")
    header = ["Sequence"]
    if "toxin" in active:
        header.append("ToxinCLF_P")
    if "hemo" in active:
        header.append("HemoCLF_P")
    if "activity" in active:
        header.append("Activity")
    if "agent" in active:
        header.append("AgentQuality")
    if any("toxinpred3" in v for v in extra.values()):
        header.append("ToxinPred3_HybridScore")
    if any("hemopi2_hc50" in v for v in extra.values()):
        header.append("HemoPI2_HC50_uM")
    if any("amplit" in v for v in extra.values()):
        header.append("AMPLiT_Score")
    header.append("Gen")

    rows = _ordered_members(species)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for ind in rows:
            line = [ind.seq]
            if "toxin" in active:
                line.append(round(ind.score("toxin"), 6))
            if "hemo" in active:
                line.append(round(ind.score("hemo"), 6))
            if "activity" in active:
                line.append(round(ind.score("activity"), 6))
            if "agent" in active:
                v = ind.scores.get("agent")
                line.append(round(v, 4) if v is not None else "")
            ev = extra.get(ind.seq, {})
            if "ToxinPred3_HybridScore" in header:
                v = ev.get("toxinpred3")
                line.append(round(v, 6) if v is not None else "")
            if "HemoPI2_HC50_uM" in header:
                v = ev.get("hemopi2_hc50")
                line.append(round(v, 3) if v is not None else "")
            if "AMPLiT_Score" in header:
                v = ev.get("amplit")
                line.append(round(v, 6) if v is not None else "")
            line.append(int(ind.gen))
            w.writerow(line)
    log.info("Final CSV: %s (%d rows)", path, len(rows))
    return path


def write_final_fasta(species: Sequence[Species], out_dir: str,
                      active: Sequence[str],
                      extra: Optional[Dict[str, Dict[str, float]]] = None
                      ) -> str:
    extra = extra or {}
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "solutions.fasta")
    rows = _ordered_members(species)
    lines: List[str] = []
    for i, ind in enumerate(rows, 1):
        parts = [f"seq_{i:04d}"]
        if "toxin" in active:
            parts.append(f"toxin={ind.score('toxin'):.6f}")
        if "hemo" in active:
            parts.append(f"hemo={ind.score('hemo'):.6f}")
        if "activity" in active:
            parts.append(f"activity={ind.score('activity'):.6f}")
        if "agent" in active:
            parts.append(f"agent={ind.score('agent'):.4f}")
        parts.append(f"fitness={ind.fitness:.6f}")
        ev = extra.get(ind.seq, {})
        if "toxinpred3" in ev:
            parts.append(f"toxin3={ev['toxinpred3']:.6f}")
        if "hemopi2_hc50" in ev:
            parts.append(f"hemo_hc50={ev['hemopi2_hc50']:.3f}")
        if "amplit" in ev:
            parts.append(f"amplit={ev['amplit']:.6f}")
        lines.append(">" + " ".join(parts))
        lines.append(ind.seq)

    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write("\n".join(lines) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    log.info("Final FASTA: %s (%d rows)", path, len(rows))
    return path


def copy_config_snapshot(cfg, paths) -> None:
    
    os.makedirs(paths.run_dir, exist_ok=True)
    with open(os.path.join(paths.run_dir, "config.json"), "w") as f:
        json.dump(cfg.to_dict(), f, ensure_ascii=False, indent=2,
                  default=str)