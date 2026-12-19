#!/usr/bin/env python3


from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

from ea2 import reporting
from ea2.config import Config, RunPaths
from ea2.filters import PHYCHEM_KEYS
from ea2.loop import Evolution

VALID_PROXIES = ("toxin", "hemo", "activity")


def parse_proxies(text: Optional[str], no_activity: bool) -> List[str]:
    items = [x.strip().lower() for x in (text or "").split(",") if x.strip()]
    bad = [x for x in items if x not in VALID_PROXIES]
    if bad:
        raise ValueError(f"invalid proxy: {bad}; choices: {VALID_PROXIES}")
    if no_activity:
        items = [x for x in items if x != "activity"]
    items = list(dict.fromkeys(items))
    if not items:
        raise ValueError("at least one proxy must be enabled")
    return items


def parse_phychem_range(text: Optional[str]
                        ) -> Optional[Dict[str, Tuple[float, float]]]:
    
    if not text:
        return None
    out: Dict[str, Tuple[float, float]] = {}
    for part in text.split(";"):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"invalid format: {part} (expected dim=lo,hi)")
        key, val = (x.strip() for x in part.split("=", 1))
        if key not in PHYCHEM_KEYS:
            raise ValueError(f"invalid physicochemical dimension: {key}; choices: {PHYCHEM_KEYS}")
        try:
            lo, hi = (float(x) for x in val.split(","))
        except ValueError as exc:
            raise ValueError(f"{key} invalid value: {val}") from exc
        if lo > hi:
            raise ValueError(f"{key}: lo={lo} > hi={hi}")
        out[key] = (lo, hi)
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="AMP fixed-island evolution (EA v2)")
    p.add_argument("-o", "--output-dir", default="evo2_output",
                   help="output directory for all artifacts")

    
    p.add_argument("--pop-size", type=int, default=100,
                   help="initial sequence count = initial island count")
    p.add_argument("--init-reference", default=None)
    p.add_argument("--init-fasta", default=None,
                   help="load initial population from FASTA (skip DAMP sampling; "
                        "S0 only receives agent scores, no pass filter)")
    p.add_argument("--phychem-range", default=None,
                   help="hard physicochemical bounds: length=12,30;net_charge=2,9;...")
    p.add_argument("--ned-threshold", type=float, default=0.25)
    p.add_argument("--no-ned", action="store_true")
    p.add_argument("--replenish-max-iter", type=int, default=2)

    
    p.add_argument("--generations", type=int, default=20)
    p.add_argument("--d1-reference", choices=["best", "random", "last", "rank"],
                   default="best",
                   help="D1 reference: best=island best; random=random member; "
                        "last=random new member from last gen; "
                        "rank=rank-weighted random (weight rank_decay**rank)")
    p.add_argument("--rank-decay", type=float, default=0.7,
                   help="decay base for rank mode (0<p<=1, default 0.7)")
    p.add_argument("--species-capacity", type=int, default=10,
                   help="max individuals per island (N)")
    p.add_argument("--children-per-species", type=int, default=None,
                   help="diffusion children per island per generation M (default = N)")
    p.add_argument("--child-ned-threshold", type=float, default=None,
                   help="child nED threshold vs island center "
                        "(default: schedule from start to end)")
    p.add_argument("--global-ned-reference", default=None,
                   help="reference sequence for global nED constraint (fixed root); "
                        "all D1/D2 children must satisfy it")
    p.add_argument("--global-ned-threshold", type=float, default=None,
                   help="global nED upper bound (vs --global-ned-reference)")
    p.add_argument("--cull-fraction", type=float, default=0.10)
    p.add_argument("--crossover-attempts-factor", type=int, default=3)
    p.add_argument("--new-species-protection", type=int, default=1)

    
    p.add_argument("--diffusion-cfg", type=float, default=None,
                   help="fixed CFG; if omitted, D1 ramps up and D2 stays fixed low")
    p.add_argument("--diffusion-cfg-start", type=float, default=0.80)
    p.add_argument("--diffusion-cfg-end", type=float, default=1.25)
    p.add_argument("--diffusion-cfg-new", type=float, default=0.60,
                   help="fixed CFG for new islands in D2")
    p.add_argument("--diffusion-cfg-warmup", type=float, default=0.50,
                   help="fraction of generations used to ramp D1 CFG")
    p.add_argument("--diffusion-cfg-stag-step", type=float, default=0.10,
                   help="D1 CFG increment per stagnation")
    p.add_argument("--diffusion-cfg-d2-follow", action="store_true",
                   help="D2 (new islands) follows the D1 CFG schedule")
    p.add_argument("--diffusion-cfg-max", type=float, default=1.50)
    p.add_argument("--child-ned-start", type=float, default=0.55)
    p.add_argument("--child-ned-end", type=float, default=0.40)
    p.add_argument("--stagnation-patience", type=int, default=3)
    p.add_argument("--stagnation-eps", type=float, default=1e-4)

    
    p.add_argument("--active-proxies", default="toxin,hemo,activity")
    p.add_argument("--no-activity", action="store_true")
    p.add_argument("--weight-toxin", type=float, default=1.0)
    p.add_argument("--weight-hemo", type=float, default=1.0)
    p.add_argument("--weight-activity", type=float, default=1.0)
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--final-rescore", default="none",
                   choices=["none", "toxin", "hemo", "activity", "both", "all"])

    
    p.add_argument("--user-intent", default=None)
    p.add_argument("--llm-batch-size", type=int, default=100)
    p.add_argument("--llm-max-workers", type=int, default=4)
    p.add_argument("--llm-reasoning-effort", default="high",
                   choices=["low", "high", "max"])
    p.add_argument("--api-key-file", default=None)
    p.add_argument("--agent-score", action="store_true",
                   help="ask Agent to return a 0-100 quality score as the 4th "
                        "fitness component (requires --user-intent)")
    p.add_argument("--weight-agent", type=float, default=1.0,
                   help="Agent quality score weight (default 1.0)")
    p.add_argument("--agent-fail-fast", type=int, default=0,
                   help="abort when failed batches in a generation reach this value (0 = off)")
    p.add_argument("--agent-replay", default=None,
                   help="previous logs/agent_feedback.jsonl path: reuse verdicts "
                        "by (stage, gen, seq) without calling the LLM")
    p.add_argument("--population-dump", action="store_true",
                   help="write all members per generation to results/population/gen_XX.csv")

    
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--checkpoint-every", type=int, default=1)
    p.add_argument("--detail", default="sample",
                   choices=["summary", "sample", "all"])
    p.add_argument("--resume", action="store_true",
                   help="resume from <output-dir>/checkpoints/state.pkl")
    p.add_argument("--resume-from", default=None)
    p.add_argument("--auto-resume", action="store_true")
    return p


def config_from_args(args) -> Config:
    return Config(
        pop_size=args.pop_size,
        init_reference=args.init_reference,
        phychem_range=parse_phychem_range(args.phychem_range),
        ned_threshold=None if args.no_ned else args.ned_threshold,
        replenish_max_iter=args.replenish_max_iter,
        generations=args.generations,
        d1_reference=args.d1_reference,
        rank_decay=args.rank_decay,
        species_capacity=args.species_capacity,
        children_per_species=args.children_per_species,
        child_ned_threshold=args.child_ned_threshold,
        global_ned_reference=args.global_ned_reference,
        global_ned_threshold=args.global_ned_threshold,
        cull_fraction=args.cull_fraction,
        crossover_attempts_factor=args.crossover_attempts_factor,
        new_species_protection=args.new_species_protection,
        diffusion_cfg=args.diffusion_cfg,
        diffusion_cfg_start=args.diffusion_cfg_start,
        diffusion_cfg_end=args.diffusion_cfg_end,
        diffusion_cfg_new_species=args.diffusion_cfg_new,
        diffusion_cfg_warmup_frac=args.diffusion_cfg_warmup,
        diffusion_cfg_stagnation_step=args.diffusion_cfg_stag_step,
        diffusion_cfg_max=args.diffusion_cfg_max,
        diffusion_cfg_d2_follow=args.diffusion_cfg_d2_follow,
        child_ned_start=args.child_ned_start,
        child_ned_end=args.child_ned_end,
        stagnation_patience=args.stagnation_patience,
        stagnation_eps=args.stagnation_eps,
        active_proxies=parse_proxies(args.active_proxies, args.no_activity),
        weights={"toxin": args.weight_toxin,
                 "hemo": args.weight_hemo,
                 "activity": args.weight_activity,
                 "agent": args.weight_agent},
        device=args.device,
        user_intent=args.user_intent,
        llm_batch_size=args.llm_batch_size,
        llm_max_workers=args.llm_max_workers,
        llm_reasoning_effort=args.llm_reasoning_effort,
        api_key_file=args.api_key_file,
        agent_score=args.agent_score,
        agent_score_weight=args.weight_agent,
        agent_fail_fast=args.agent_fail_fast,
        agent_replay=args.agent_replay,
        population_dump=args.population_dump,
        init_fasta=args.init_fasta,
        seed=args.seed,
        checkpoint_every=args.checkpoint_every,
        final_rescore=args.final_rescore,
        detail_level=args.detail,
    )


def main() -> None:
    args = build_parser().parse_args()
    cfg = config_from_args(args)
    paths = RunPaths(args.output_dir)
    paths.ensure()
    reporting.setup_logger(paths.log_file)
    reporting.banner(cfg, paths)
    reporting.copy_config_snapshot(cfg, paths)

    evo = Evolution(cfg, paths)

    resume_from = args.resume_from
    if args.resume and not resume_from:
        resume_from = paths.checkpoint
    evo.run(resume_path=resume_from, auto_resume=args.auto_resume)


if __name__ == "__main__":
    main()