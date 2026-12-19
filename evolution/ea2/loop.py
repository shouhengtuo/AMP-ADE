

from __future__ import annotations

import csv
import json
import logging
import os
import random
import time
from typing import Dict, List, Optional, Sequence, Tuple

from . import checkpoint, reporting
from .agent import filter_semantic, load_agent_replay
from .config import Config, RunPaths
from .diffusion import get_generator
from .evaluator import Evaluator, final_rescore
from .filters import filter_ned, filter_physchem, is_valid
from .fitness import assign_fitness
from .genome import Individual, Species, dedup_individuals
from .operators import crossover
from .seed import seed_everything

log = logging.getLogger("ea2")


def _agent_suffix(stats: Dict, records: Sequence[Dict]) -> str:
    
    parts = []
    scores = [r["score"] for r in records if r.get("score") is not None]
    if scores:
        parts.append(f"score mean={sum(scores) / len(scores):.1f} "
                     f"min={min(scores):.0f} max={max(scores):.0f}")
    if stats.get("recovered_batches"):
        parts.append(f"recovered={stats['recovered_batches']}")
    if stats.get("retried_batches"):
        parts.append(f"retried={stats['retried_batches']}")
    if stats.get("unparsed_items"):
        parts.append(f"unparsed={stats['unparsed_items']}")
    return (" | " + " ".join(parts)) if parts else ""


def _warn_agent_errors(stats: Dict) -> None:
    
    if stats.get("err_batches"):
        log.warning("  Agent failed batches %d/%d (fail-open, batch passed, "
                    "no score for these batches)",
                    stats["err_batches"], stats.get("llm_calls", 0))


class Evolution:
    

    def __init__(self, cfg: Config, paths: RunPaths,
                 generator=None, evaluator=None):
        self.cfg = cfg
        self.paths = paths
        seed_everything(cfg.seed)
        self.rng = random.Random(cfg.seed)
        
        self.evaluator = evaluator or Evaluator(cfg, paths.run_dir)
        self.generator = generator or get_generator(cfg)
        self.trace = reporting.TraceRecorder(cfg)
        self.species: List[Species] = []
        self.gen = 0
        self._next_sid = 0
        self._weights = cfg.normalized_weights()
        
        self._stagnation = 0
        self._best_fitness = 0.0
        
        self._agent_scores: Dict[str, float] = {}

    
    
    
    def initialize(self) -> None:
        cfg = self.cfg
        t0 = time.time()
        log.info("[S0] Generating initial population (DAMP, target %d; one island per sequence)",
                 cfg.pop_size)

        collected: List[str] = []
        rounds = 0
        
        
        max_rounds = max(200, cfg.pop_size * 5)
        if cfg.init_fasta:
            seqs = self._load_init_fasta(cfg.init_fasta)
            log.info("[S0] Loaded from FASTA: %s (%d sequences, skipping DAMP sampling)",
                     cfg.init_fasta, len(seqs))
            if cfg.user_intent:
                self._score_only_agent(seqs)
        else:
            while len(collected) < cfg.pop_size and rounds < max_rounds:
                rounds += 1
                raw = self.generator.generate(
                    cfg.pop_size, reference=cfg.init_reference,
                    cfg_w=cfg.cfg_d1(0))
                passed = self._filter_initial(raw)
                collected.extend(passed)
                collected = list(dict.fromkeys(collected))
                log.info("  Round %d: generated %d -> passed %d -> collected %d",
                         rounds, len(raw), len(passed), len(collected))
            if len(collected) < cfg.pop_size:
                raise RuntimeError(
                    f"Insufficient initial population: {len(collected)}/{cfg.pop_size}, "
                    f"tried {rounds} rounds; relax filters or check generator")
            seqs = collected[:cfg.pop_size]

        inds = [Individual(seq=s, origin="init", gen=0) for s in seqs]
        self._evaluate(inds)
        self._attach_agent_scores(inds)
        assign_fitness(inds, self.cfg.active_proxies, self._weights)
        reporting.log_distribution(inds, "initial population")

        
        
        ordered = sorted(inds, key=lambda x: (-x.fitness, x.seq))
        for ind in ordered:
            sp = Species(self._new_sid(), born_gen=0)
            sp.add(ind)
            self.species.append(sp)

        self.gen = 0
        self.trace.record_init(self.species, len(self.species), len(inds))
        total = len(self.species) * cfg.species_capacity
        log.info("[S0] Done: P=%d -> %d islands (one per sequence), "
                 "capacity N=%d, steady-state max=%d, %.1fs",
                 len(inds), len(self.species), cfg.species_capacity, total,
                 time.time() - t0)
        self._log_species("initial islands")

    
    
    
    def step(self, gen: int) -> None:
        cfg = self.cfg
        t0 = time.time()
        log.info("")
        log.info("=" * 68)
        log.info("[Gen %d/%d] islands=%d population=%d", gen, cfg.generations,
                 len(self.species), self._population_size())
        cfg_d1 = cfg.cfg_d1(gen, self._stagnation)
        cfg_d2 = cfg.cfg_d2(gen, self._stagnation)
        child_ned = cfg.child_ned_at(gen)
        log.info("  CFG: D1=%.2f D2=%.2f | child nED<=%.2f | stagnation=%d",
                 cfg_d1, cfg_d2, child_ned, self._stagnation)
        reporting.log_distribution(
            [i for sp in self.species for i in sp], "population")

        
        t1 = time.time()
        added = self._expand_all(gen, cfg_d1, child_ned)
        log.info("[D1] Intraspecific diffusion done: %d newly evaluated, %.1fs",
                 added, time.time() - t1)

        
        t2 = time.time()
        created = self._create_species(gen, cfg_d2, child_ned)
        log.info("[D2] New islands: %d (attempts %dx), %.1fs",
                 created, cfg.crossover_attempts_factor, time.time() - t2)

        
        t3 = time.time()
        culled = self._cull_species(gen, created)
        log.info("[D3] Culled islands: %d, %.1fs", culled, time.time() - t3)

        self.gen = gen
        self._log_species(f"Gen {gen} end")

        members = [i for sp in self.species for i in sp]
        unique = len(set(i.seq for i in members))
        log.info("  Unique sequences: %d/%d (%.1f%%)", unique, len(members),
                 100.0 * unique / max(len(members), 1))
        best = max((i.fitness for i in members), default=0.0)
        mean = sum(i.fitness for i in members) / max(len(members), 1)
        
        if best - self._best_fitness < cfg.stagnation_eps:
            self._stagnation += 1
        else:
            self._stagnation = 0
            self._best_fitness = best
        log.info("[Gen %d] Done: islands=%d population=%d best=%.4f mean=%.4f "
                 "stagnation=%d %.1fs",
                 gen, len(self.species), len(members), best, mean,
                 self._stagnation, time.time() - t0)

        self.trace.record_generation(
            gen, self.species, culled, created,
            cfg_d1=cfg_d1, cfg_d2=cfg_d2, child_ned=child_ned,
            stagnation=self._stagnation)
        reporting.write_generation_row(self.paths.summary_csv, {
            "gen": gen, "species": len(self.species),
            "population": len(members), "best_fitness": round(best, 6),
            "mean_fitness": round(mean, 6), "culled": culled,
            "created": created,
            "cfg_d1": round(cfg_d1, 3), "cfg_d2": round(cfg_d2, 3),
            "child_ned": round(child_ned, 3),
            "stagnation": self._stagnation})
        self._dump_population(gen)

    
    
    
    def _dump_population(self, gen: int) -> None:
        
        if not self.cfg.population_dump:
            return
        out_dir = os.path.join(self.paths.root, "results", "population")
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, f"gen_{gen:02d}.csv")
        tmp = path + ".tmp"
        cols = ["gen", "sid", "born_gen", "origin", "seq", "fitness",
                "toxin", "hemo", "activity", "agent"]
        n = 0
        with open(tmp, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(cols)
            for sp in self.species:
                for ind in sp:
                    sc = ind.scores or {}
                    writer.writerow([
                        gen, sp.sid, ind.gen, ind.origin, ind.seq,
                        f"{ind.fitness:.6f}",
                        f"{sc.get('toxin', float('nan')):.6f}",
                        f"{sc.get('hemo', float('nan')):.6f}",
                        f"{sc.get('activity', float('nan')):.6f}",
                        f"{sc.get('agent', float('nan')):.6f}",
                    ])
                    n += 1
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
        log.info("[Gen %d] Population snapshot: %d -> %s", gen, n,
                 os.path.relpath(path, self.paths.root))

    
    
    
    def _expand_all(self, gen: int, cfg_w: float,
                    child_ned: float) -> int:
        
        cfg = self.cfg
        plans = []                      
        n_global_rej = 0
        n_rank_ref = 0                  
        n_rank_best = 0                 
        for sp in list(self.species):
            if cfg.d1_reference == "last":
                
                ref = sp.random_last_gen(self.rng)
                if ref is None:
                    ref = sp.best()
            elif cfg.d1_reference == "random":
                ref = sp.random_member(self.rng)
            elif cfg.d1_reference == "rank":
                
                ref = sp.ranked_member(self.rng, cfg.rank_decay)
                if ref is None:
                    ref = sp.best()
                if ref is not None:
                    n_rank_ref += 1
                    top = sp.best()
                    if top is not None and ref.seq == top.seq:
                        n_rank_best += 1
            else:
                ref = sp.best()
            if ref is None:
                continue
            raw = self.generator.generate(cfg.n_children,
                                          reference=ref.seq, cfg_w=cfg_w)
            pre, n_rej = self._prefilter(raw, reference=ref.seq,
                                         threshold=child_ned)
            n_global_rej += n_rej
            plans.append([sp, pre, ref.seq])

        if cfg.d1_reference == "rank" and n_rank_ref:
            log.info("[D1] rank reference: %d islands, %d hit island best "
                     "(%.1f%%, expected %.1f%%)",
                     n_rank_ref, n_rank_best,
                     100.0 * n_rank_best / n_rank_ref,
                     100.0 / sum(cfg.rank_decay ** r
                                 for r in range(cfg.species_capacity)))

        if cfg.global_ned_reference and cfg.global_ned_threshold is not None:
            log.info("[D1] global nED<=%.2f (vs root) rejected %d",
                     cfg.global_ned_threshold, n_global_rej)

        if cfg.user_intent:
            pool = list(dict.fromkeys(s for _, p, _ in plans for s in p))
            if pool:
                passed, stats, records, responses = filter_semantic(
                    pool, cfg.user_intent, cfg.llm_batch_size,
                    cfg.api_key_file, cfg.llm_max_workers,
                    cfg.llm_reasoning_effort, stage="D1", gen=gen)
                log.info("  Agent D1: %d → %d (%.1f%%)%s",
                         stats["input"], stats["passed"],
                         100.0 * stats["passed"]
                         / max(stats["input"], 1),
                         _agent_suffix(stats, records))
                _warn_agent_errors(stats)
                self._check_agent_health(stats)
                self._absorb_agent_records(records)
                self._write_agent_feedback("D1", gen, records, stats, responses)
                allowed = set(passed)
                for row in plans:
                    row[1] = [s for s in row[1] if s in allowed]

        pooled = list(dict.fromkeys(s for _, seqs, _ in plans for s in seqs))
        scores = self.evaluator.score(pooled) if pooled else {}

        added = 0
        for sp, seqs, _ in plans:
            if not seqs:
                continue
            inds = [Individual(seq=s, origin="diffusion", gen=gen)
                    for s in seqs]
            for ind in inds:
                ind.scores = dict(scores.get(ind.seq, {}))
            self._attach_agent_scores(inds)
            assign_fitness(inds, cfg.active_proxies, self._weights)
            sp.extend(inds)
            sp.trim(cfg.species_capacity)
            added += len(inds)
        return added

    
    
    
    def _create_species(self, gen: int, cfg_w: float,
                        child_ned: float) -> int:
        cfg = self.cfg
        n_species = len(self.species)
        target = cfg.cull_count(n_species)
        if target <= 0:
            return 0

        attempts = max(target, target * cfg.crossover_attempts_factor)
        centers: List[str] = []
        seen: set = set()
        for _ in range(attempts):
            if len(centers) >= target:
                break
            if len(self.species) < 2:
                break
            a, b = self.rng.sample(self.species, 2)
            pa = a.random_member(self.rng)
            pb = b.random_member(self.rng)
            if pa is None or pb is None:
                continue
            child = crossover(pa.seq, pb.seq, self.rng)
            if child is None or child in seen:
                continue
            seen.add(child)
            centers.append(child)

        
        plans: List[List] = []
        n_global_rej = 0
        for center in centers:
            raw = self.generator.generate(cfg.species_capacity,
                                          reference=center, cfg_w=cfg_w)
            pre, n_rej = self._prefilter(raw, reference=center,
                                         threshold=child_ned)
            n_global_rej += n_rej
            plans.append([center, pre])
        if cfg.global_ned_reference and cfg.global_ned_threshold is not None:
            log.info("[D2] global nED<=%.2f (vs root) rejected %d",
                     cfg.global_ned_threshold, n_global_rej)

        if cfg.user_intent:
            pool = list(dict.fromkeys(s for _, p in plans for s in p))
            if pool:
                passed, stats, records, responses = filter_semantic(
                    pool, cfg.user_intent, cfg.llm_batch_size,
                    cfg.api_key_file, cfg.llm_max_workers,
                    cfg.llm_reasoning_effort, stage="D2", gen=gen)
                log.info("  Agent D2: %d → %d (%.1f%%)%s",
                         stats["input"], stats["passed"],
                         100.0 * stats["passed"]
                         / max(stats["input"], 1),
                         _agent_suffix(stats, records))
                _warn_agent_errors(stats)
                self._check_agent_health(stats)
                self._absorb_agent_records(records)
                self._write_agent_feedback("D2", gen, records, stats, responses)
                allowed = set(passed)
                for row in plans:
                    row[1] = [s for s in row[1] if s in allowed]

        
        pooled = list(dict.fromkeys(s for _, seqs in plans for s in seqs))
        scores = self.evaluator.score(pooled) if pooled else {}

        created = 0
        for center, seqs in plans:
            if not seqs:
                continue
            inds = [Individual(seq=s, origin="cross+diffusion", gen=gen)
                    for s in seqs]
            for ind in inds:
                ind.scores = dict(scores.get(ind.seq, {}))
            self._attach_agent_scores(inds)
            assign_fitness(inds, cfg.active_proxies, self._weights)
            sp = Species(self._new_sid(), born_gen=gen,
                         protected_until=gen + cfg.new_species_protection)
            sp.extend(inds)
            sp.trim(cfg.species_capacity)
            if sp:
                self.species.append(sp)
                created += 1
        if created < target:
            log.warning("crossover attempts %d created only %d/%d new islands",
                        attempts, created, target)
        return created

    
    
    
    def _cull_species(self, gen: int, n_create: int) -> int:
        if n_create <= 0 or len(self.species) <= 1:
            return 0
        candidates = [sp for sp in self.species
                      if sp.protected_until <= gen]
        if not candidates:
            return 0
        n_cull = min(n_create, len(candidates), len(self.species) - 1)
        if n_cull <= 0:
            return 0
        candidates.sort(key=lambda sp: (
            sp.best().fitness if sp.best() else 0.0, sp.sid))
        doomed = {id(sp) for sp in candidates[:n_cull]}
        self.species = [sp for sp in self.species if id(sp) not in doomed]
        return n_cull

    
    
    
    def _filter_initial(self, seqs: Sequence[str]) -> List[str]:
        cfg = self.cfg
        seqs = [s.strip().upper() for s in seqs if is_valid(s.strip().upper())]
        passed, _ = filter_physchem(seqs, cfg.phychem_range)
        passed, _ = filter_ned(passed, cfg.init_reference, cfg.ned_threshold)
        passed, _ = filter_ned(passed, cfg.global_ned_reference,
                               cfg.global_ned_threshold)
        if cfg.user_intent:
            passed, stats, records, responses = filter_semantic(
                passed, cfg.user_intent, cfg.llm_batch_size,
                cfg.api_key_file, cfg.llm_max_workers,
                cfg.llm_reasoning_effort, stage="S0", gen=0)
            log.info("  Agent: %d → %d%s", stats["input"], stats["passed"],
                     _agent_suffix(stats, records))
            _warn_agent_errors(stats)
            self._check_agent_health(stats)
            self._absorb_agent_records(records)
            self._write_agent_feedback("S0", 0, records, stats, responses)
        return passed

    def _prefilter(self, seqs: Sequence[str], reference: str,
                   threshold: float) -> Tuple[List[str], int]:
        
        cfg = self.cfg
        seqs = [s.strip().upper() for s in seqs if is_valid(s.strip().upper())]
        passed, _ = filter_physchem(seqs, cfg.phychem_range)
        passed, _ = filter_ned(passed, reference, threshold)
        n_before = len(passed)
        passed, _ = filter_ned(passed, cfg.global_ned_reference,
                               cfg.global_ned_threshold)
        return passed, n_before - len(passed)

    def _evaluate(self, inds: Sequence[Individual]) -> None:
        if not inds:
            return
        scores = self.evaluator.score([i.seq for i in inds])
        for ind in inds:
            ind.scores = dict(scores.get(ind.seq, {}))

    
    
    
    def _absorb_agent_records(self, records: Sequence[Dict]) -> None:
        
        for rec in records:
            score = rec.get("score")
            if score is not None:
                self._agent_scores[rec["seq"]] = float(score) / 100.0

    def _attach_agent_scores(self, inds: Sequence[Individual]) -> None:
        
        if not self.cfg.agent_score:
            return
        for ind in inds:
            score = self._agent_scores.get(ind.seq)
            if score is not None:
                ind.scores["agent"] = score

    def _write_agent_feedback(self, stage: str, gen: int,
                              records: Sequence[Dict],
                              stats: Dict,
                              responses: Optional[Sequence[Dict]] = None
                              ) -> None:
        
        if not records and not responses:
            return
        ts = time.strftime("%Y-%m-%dT%H:%M:%S")
        os.makedirs(self.paths.log_dir, exist_ok=True)

        if records:
            path = os.path.join(self.paths.log_dir, "agent_feedback.jsonl")
            payload = {
                "ts": ts,
                "stage": stage,
                "gen": gen,
                "input": stats.get("input"),
                "passed": stats.get("passed"),
                "err_batches": stats.get("err_batches", 0),
                "items": list(records),
            }
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
                fh.flush()
                os.fsync(fh.fileno())

        if responses:
            raw_path = os.path.join(self.paths.log_dir, "agent_raw.jsonl")
            with open(raw_path, "a", encoding="utf-8") as fh:
                for resp in responses:
                    fh.write(json.dumps({
                        "ts": ts,
                        "stage": stage,
                        "gen": gen,
                        "batch": resp.get("batch"),
                        "n": resp.get("n"),
                        "err": resp.get("err"),
                        "mode": resp.get("mode"),
                        "missing": resp.get("missing"),
                        "raw": resp.get("raw"),
                        "raw_retry": resp.get("raw_retry"),
                    }, ensure_ascii=False) + "\n")
                fh.flush()
                os.fsync(fh.fileno())

    def _check_agent_health(self, stats: Dict) -> None:
        
        limit = int(self.cfg.agent_fail_fast or 0)
        if limit and stats.get("err_batches", 0) >= limit:
            raise RuntimeError(
                f"Agent failed batches {stats['err_batches']} >= {limit}"
                f" (--agent-fail-fast): stopping to avoid neutral-score fitness pollution")

    def _load_init_fasta(self, path: str) -> List[str]:
        
        seqs: List[str] = []
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith(">"):
                    continue
                seq = line.upper()
                if is_valid(seq):
                    seqs.append(seq)
        seqs = list(dict.fromkeys(seqs))
        if len(seqs) < self.cfg.pop_size:
            raise RuntimeError(
                f"init_fasta has too few usable sequences: {len(seqs)}/{self.cfg.pop_size}")
        return seqs[:self.cfg.pop_size]

    def _score_only_agent(self, seqs: Sequence[str]) -> None:
        
        cfg = self.cfg
        _, stats, records, responses = filter_semantic(
            seqs, cfg.user_intent, cfg.llm_batch_size,
            cfg.api_key_file, cfg.llm_max_workers,
            cfg.llm_reasoning_effort, stage="S0-scoreonly", gen=0)
        log.info("  Agent (S0 scoring only): %d -> scored %d, failed batches %d%s",
                 stats["input"], stats.get("scored", 0),
                 stats.get("err_batches", 0), _agent_suffix(stats, records))
        _warn_agent_errors(stats)
        self._check_agent_health(stats)
        self._absorb_agent_records(records)
        self._write_agent_feedback("S0-scoreonly", 0, records, stats, responses)

    
    
    
    def _new_sid(self) -> int:
        sid = self._next_sid
        self._next_sid += 1
        return sid

    def _population_size(self) -> int:
        return sum(len(sp) for sp in self.species)

    def _log_species(self, label: str) -> None:
        if self.cfg.detail_level == "summary":
            return
        rows = []
        for sp in sorted(self.species,
                         key=lambda x: -(x.best().fitness if x.best() else 0)):
            best = sp.best()
            rows.append((sp.sid, len(sp), best.fitness if best else 0.0,
                         best.seq if best else ""))
        log.info("  %s: %d islands", label, len(rows))
        show = rows if self.cfg.detail_level == "all" else rows[:8]
        for sid, n, fit, seq in show:
            log.info("    species %02d: n=%2d best=%.4f %s", sid, n, fit, seq)
        if len(rows) > len(show):
            log.info("    ... %d more islands", len(rows) - len(show))

    
    
    
    def _save_checkpoint(self) -> None:
        payload = {
            "config_fingerprint": self.cfg.fingerprint(),
            "gen": self.gen,
            "next_sid": self._next_sid,
            "stagnation": self._stagnation,
            "best_fitness": self._best_fitness,
            "species": [sp.to_state() for sp in self.species],
            "cache": self.evaluator.cache,
            "rng": checkpoint.capture_rng(self.rng),
            "trace": self.trace.data,
        }
        checkpoint.save(self.paths.checkpoint, payload)

    def _load_checkpoint(self, path: str) -> bool:
        payload = checkpoint.load(path)
        if payload is None:
            log.warning("checkpoint not found: %s", path)
            return False
        if payload.get("config_fingerprint") != self.cfg.fingerprint():
            log.error("config fingerprint mismatch; refusing resume: checkpoint=%s current=%s",
                      payload.get("config_fingerprint"),
                      self.cfg.fingerprint())
            return False
        self.gen = int(payload["gen"])
        self._next_sid = int(payload.get("next_sid", 0))
        self._stagnation = int(payload.get("stagnation", 0))
        self._best_fitness = float(payload.get("best_fitness", 0.0))
        self.species = [Species.from_state(s) for s in payload["species"]]
        self.evaluator.load_cache_dict(payload.get("cache", {}))
        checkpoint.restore_rng(payload.get("rng", {}), self.rng)
        self.trace.data = payload.get("trace", self.trace.data)
        log.info("Resumed: gen=%d, islands=%d, population=%d", self.gen,
                 len(self.species), self._population_size())
        return True

    
    
    
    def run(self, resume_path: Optional[str] = None,
            auto_resume: bool = False) -> None:
        cfg = self.cfg
        started = time.time()

        if cfg.agent_replay:
            n = load_agent_replay(cfg.agent_replay)
            log.info("Agent replay cache: %d verdicts (%s)", n, cfg.agent_replay)

        if resume_path:
            ok = self._load_checkpoint(resume_path)
            if not ok:
                raise RuntimeError(
                    f"explicit resume requested but checkpoint unavailable: {resume_path}")
        elif auto_resume:
            ok = self._load_checkpoint(self.paths.checkpoint)
        else:
            ok = False

        if not ok:
            self.initialize()
            self._save_checkpoint()
            self._dump_population(0)
        else:
            self.evaluator.load_cache()

        for gen in range(self.gen + 1, cfg.generations + 1):
            self.step(gen)
            if cfg.checkpoint_every and gen % cfg.checkpoint_every == 0:
                self._save_checkpoint()

        self._finalize()
        log.info("Total time: %.1fs", time.time() - started)

    
    
    
    def _finalize(self) -> None:
        cfg = self.cfg
        members = dedup_individuals(i for sp in self.species for i in sp)
        best = max((i.fitness for i in members), default=0.0)
        log.info("")
        log.info("=" * 68)
        log.info("[Done] islands=%d population=%d best=%.4f", len(self.species),
                 len(members), best)
        for sp in sorted(self.species,
                         key=lambda x: -(x.best().fitness if x.best() else 0)):
            b = sp.best()
            log.info("  species %02d: n=%2d best=%.4f %s", sp.sid, len(sp),
                     b.fitness if b else 0.0, b.seq if b else "")
        log.info("=" * 68)

        extra: Dict[str, Dict[str, float]] = {}
        if cfg.final_rescore != "none":
            if cfg.final_rescore == "all":
                which = ["toxin", "hemo", "activity"]
            elif cfg.final_rescore == "both":
                which = ["toxin", "hemo"]
            else:
                which = [cfg.final_rescore]
            log.info("Final rescore: %s", " + ".join(which))
            extra = final_rescore([i.seq for i in members],
                                  self.paths.run_dir, which)

        reporting.write_final_csv(self.species, self.paths.final_dir,
                                  cfg.active_proxies, extra)
        reporting.write_final_fasta(self.species, self.paths.final_dir,
                                    cfg.active_proxies, extra)
        self.trace.record_final(self.species, len(members))
        self.trace.save(self.paths.trace_json)
        self.evaluator.save_cache()
        self.evaluator.close()