#!/usr/bin/env python3


from __future__ import annotations

import platform
import shlex
import socket
import subprocess
import sys
from datetime import datetime
from pathlib import Path







POP_SIZE = 100
INIT_REFERENCE = ""            
NED_THRESHOLD = 0.25
NO_NED = False
PHYCHEM_RANGE = ""             
REPLENISH_MAX_ITER = 2


GENERATIONS = 20
SPECIES_CAPACITY = 10          
CHILDREN_PER_SPECIES = 10      
CHILD_NED_THRESHOLD = 0.0      
CULL_FRACTION = 0.10
CROSSOVER_ATTEMPTS_FACTOR = 3
NEW_SPECIES_PROTECTION = 1


DIFFUSION_CFG = 0.0            
DIFFUSION_CFG_START = 0.80     
DIFFUSION_CFG_END = 1.25       
DIFFUSION_CFG_NEW = 0.60       
DIFFUSION_CFG_WARMUP = 0.50    
DIFFUSION_CFG_STAG_STEP = 0.10
DIFFUSION_CFG_MAX = 1.50
CHILD_NED_START = 0.55
CHILD_NED_END = 0.40
STAGNATION_PATIENCE = 3
STAGNATION_EPS = 1e-4


ACTIVE_PROXIES = "toxin,hemo,activity"
WEIGHT_TOXIN = 1.0
WEIGHT_HEMO = 1.0
WEIGHT_ACTIVITY = 1.0
FINAL_RESCORE = "all"          
DEVICE = "cuda"


USER_INTENT = ""               
LLM_BATCH_SIZE = 100
LLM_MAX_WORKERS = 4
LLM_REASONING_EFFORT = "low"


SEED = 42
DETAIL = "sample"
CHECKPOINT_EVERY = 1
FOREGROUND = False
DRY_RUN = False



PROJ = Path("/home/tree/Work_area/AMP-ADE")
PYTHON = "/home/tree/Documents/miniconda3/envs/AMP-ADE/bin/python"
EA_DIR = PROJ / "evolution"
MAIN = EA_DIR / "main.py"


def _parse_proxies() -> list[str]:
    items = [x.strip().lower() for x in ACTIVE_PROXIES.split(",") if x.strip()]
    if not items:
        raise ValueError("ACTIVE_PROXIES must not be empty")
    return list(dict.fromkeys(items))


def _validate() -> list[str]:
    proxies = _parse_proxies()
    if SPECIES_CAPACITY <= 0:
        raise ValueError("SPECIES_CAPACITY must be > 0")
    if CHILDREN_PER_SPECIES < 0:
        raise ValueError("CHILDREN_PER_SPECIES must be >= 0")
    if not 0 <= CULL_FRACTION < 1:
        raise ValueError("CULL_FRACTION must be in [0,1)")
    if POP_SIZE <= 0 or GENERATIONS < 0:
        raise ValueError("POP_SIZE must be > 0, GENERATIONS >= 0")
    return proxies


def _build_command(proxies: list[str], out_dir: Path) -> list[str]:
    cmd = [
        PYTHON, "-u", str(MAIN),
        "-o", str(out_dir),
        "--pop-size", str(POP_SIZE),
        "--generations", str(GENERATIONS),
        "--species-capacity", str(SPECIES_CAPACITY),
        "--cull-fraction", str(CULL_FRACTION),
        "--crossover-attempts-factor", str(CROSSOVER_ATTEMPTS_FACTOR),
        "--new-species-protection", str(NEW_SPECIES_PROTECTION),
        "--active-proxies", ",".join(proxies),
        "--weight-toxin", str(WEIGHT_TOXIN),
        "--weight-hemo", str(WEIGHT_HEMO),
        "--weight-activity", str(WEIGHT_ACTIVITY),
        "--final-rescore", FINAL_RESCORE,
        "--device", DEVICE,
        "--seed", str(SEED),
        "--detail", DETAIL,
        "--checkpoint-every", str(CHECKPOINT_EVERY),
        "--replenish-max-iter", str(REPLENISH_MAX_ITER),
    ]
    if INIT_REFERENCE:
        cmd += ["--init-reference", INIT_REFERENCE]
    if PHYCHEM_RANGE:
        cmd += ["--phychem-range", PHYCHEM_RANGE]
    if NO_NED:
        cmd += ["--no-ned"]
    else:
        cmd += ["--ned-threshold", str(NED_THRESHOLD)]
    if CHILDREN_PER_SPECIES:
        cmd += ["--children-per-species", str(CHILDREN_PER_SPECIES)]
    if CHILD_NED_THRESHOLD:
        cmd += ["--child-ned-threshold", str(CHILD_NED_THRESHOLD)]
    if DIFFUSION_CFG > 0:
        cmd += ["--diffusion-cfg", str(DIFFUSION_CFG)]
    else:
        cmd += ["--diffusion-cfg-start", str(DIFFUSION_CFG_START),
                "--diffusion-cfg-end", str(DIFFUSION_CFG_END),
                "--diffusion-cfg-new", str(DIFFUSION_CFG_NEW),
                "--diffusion-cfg-warmup", str(DIFFUSION_CFG_WARMUP)]
    cmd += ["--diffusion-cfg-stag-step", str(DIFFUSION_CFG_STAG_STEP),
            "--diffusion-cfg-max", str(DIFFUSION_CFG_MAX),
            "--child-ned-start", str(CHILD_NED_START),
            "--child-ned-end", str(CHILD_NED_END),
            "--stagnation-patience", str(STAGNATION_PATIENCE),
            "--stagnation-eps", str(STAGNATION_EPS)]
    if USER_INTENT:
        cmd += ["--user-intent", USER_INTENT,
                "--llm-batch-size", str(LLM_BATCH_SIZE),
                "--llm-max-workers", str(LLM_MAX_WORKERS),
                "--llm-reasoning-effort", LLM_REASONING_EFFORT]
    return cmd


def _write_env(path: Path) -> None:
    lines = [
        f"time: {datetime.now().isoformat(timespec='seconds')}",
        f"host: {socket.gethostname()}",
        f"platform: {platform.platform()}",
        f"python: {sys.version}",
        f"executable: {PYTHON}",
        f"cwd: {EA_DIR}",
    ]
    try:
        import torch
        lines.append(f"torch: {torch.__version__}")
        lines.append(f"cuda_available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            lines.append(f"gpu: {torch.cuda.get_device_name(0)}")
    except Exception as exc:                     
        lines.append(f"torch: unavailable ({exc})")
    try:
        import transformers
        lines.append(f"transformers: {transformers.__version__}")
    except Exception:                            
        pass
    path.write_text("\n".join(lines) + "\n")


def _write_inputs(path: Path) -> None:
    lines = [
        "# Inputs",
        "",
        "## Local surrogate models",
        f"- ToxinCLF: {PROJ}/ToxinCLF/checkpoints/best_seed{{0,1,2}}.pt",
        f"- HemoCLF:  {PROJ}/HemoCLF/checkpoints/best_seed{{0,1,2}}.pt",
        "- ESM2 backbone: specified by cfg.esm2_model in checkpoint",
        "",
        "## Generative model",
        f"- DAMP: {PROJ}/Diffusion (50 sampling steps, interval [0, 0.2])",
        "",
        "## External rescore (final stage only)",
        f"- ToxinPred3: /home/tree/Work_area/toxinpred3-main/toxinpred3.py",
        f"- HemoPI2: conda env hemopi2",
        f"- AMPLiT: {PROJ.parent}/AMPLiT + conda env ampliT",
        "",
        "## Initial reference",
        f"- {INIT_REFERENCE or 'none (unconditional generation)'}",
    ]
    path.write_text("\n".join(lines) + "\n")


def _write_config(path: Path, cmd: list[str], out_dir: Path) -> None:
    text = f"""# Experiment config: EA v2 fixed-island evolution

## Type
One-off experiment

## Goal
Test whether fixed {POP_SIZE} islands with intraspecific diffusion, cross-island
crossover and island-level culling maintain diversity while optimizing three
proxies (ToxinCLF / HemoCLF / AMPLiT).

## Hypotheses
- Each initial unconditional sequence forms one island;
- Diffusion from the island best enables local exploitation;
- Cross-island crossover and new islands explore new regions;
- Culling 10% of islands by best fitness replaces weak islands; K stays {POP_SIZE}.

## Scripts
- Entry: `{MAIN}`
- Launcher: `{Path(__file__).resolve()}`

## Command
```bash
{shlex.join(cmd)}
```

## Environment
- Python: `{PYTHON}`
- Device: `{DEVICE}`
- See `logs/env.txt`

## Data / Inputs
See `input/INPUTS.txt`.

## Parameters
| Parameter | Value |
|---|---|
| Initial population | {POP_SIZE} (one island per sequence) |
| Initial islands K0 | {POP_SIZE} |
| Initial reference | {INIT_REFERENCE or "none"} |
| Physicochemical filter | {PHYCHEM_RANGE or "off"} |
| Initial nED threshold | {NED_THRESHOLD} (off without reference) |
| Island capacity N | {SPECIES_CAPACITY} |
| Steady-state population max | {POP_SIZE} x {SPECIES_CAPACITY} |
| Diffusion M per gen | {CHILDREN_PER_SPECIES or "= N"} |
| Child nED threshold | {CHILD_NED_THRESHOLD or f"{CHILD_NED_START}->{CHILD_NED_END}"} |
| D1 CFG | {DIFFUSION_CFG or f"{DIFFUSION_CFG_START}->{DIFFUSION_CFG_END} (first {DIFFUSION_CFG_WARMUP:.0%} generations)"} |
| D2 CFG | {DIFFUSION_CFG or DIFFUSION_CFG_NEW} |
| Stagnation trigger | {STAGNATION_PATIENCE} gens in a row, +{DIFFUSION_CFG_STAG_STEP}, max {DIFFUSION_CFG_MAX} |
| Cull fraction | {CULL_FRACTION} |
| New/culled per gen | {max(1, round(CULL_FRACTION * POP_SIZE))} islands |
| Crossover attempts factor | {CROSSOVER_ATTEMPTS_FACTOR} |
| New-island protection | {NEW_SPECIES_PROTECTION} gens |
| Re-aggregation | off (fixed {POP_SIZE} islands) |
| Generations | {GENERATIONS} |
| Proxies | {ACTIVE_PROXIES} |
| Final rescore | {FINAL_RESCORE} |
| Seed | {SEED} |

## Fitness
`f = (activity + (1 - toxin) + (1 - hemo)) / 3` (higher is better).

## Outputs
- Run directory: `{out_dir}`
- Log: `{out_dir}/logs/run.log`
- Raw stdout: `{out_dir}/logs/stdout.log`
- Summary per gen: `{out_dir}/results/generations.csv`
- Trace: `{out_dir}/results/trace.json`
- Checkpoint: `{out_dir}/checkpoints/state.pkl`
- Final results: `{out_dir}/artifacts/run/final/solutions.csv` + `.fasta`

## Resume
```bash
cd {EA_DIR}
{PYTHON} -u {MAIN} -o {out_dir} --resume
```
Config fingerprint is validated on resume; mismatches are rejected.

## Monitor
```bash
tail -f {out_dir}/logs/run.log
cat {out_dir}/logs/run.pid
```

## Stop
```bash
kill $(cat {out_dir}/logs/run.pid)
```

## Estimated time
K0={POP_SIZE}, N={SPECIES_CAPACITY}, M={CHILDREN_PER_SPECIES or SPECIES_CAPACITY}:
about {POP_SIZE}x{CHILDREN_PER_SPECIES or SPECIES_CAPACITY} diffusion children per gen
+ {max(1, round(CULL_FRACTION * POP_SIZE))}x{SPECIES_CAPACITY} D2 children.
10 islands: ~20-30 min; 100 islands: ~3-4 hours (GPU dependent).
"""
    path.write_text(text)


def main() -> None:
    proxies = _validate()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = PROJ / "experiments" / f"ea2_pop{POP_SIZE}_gen{GENERATIONS}_{stamp}"
    cmd = _build_command(proxies, out_dir)

    if DRY_RUN:
        print("Experiment dir:", out_dir)
        print("Command:", shlex.join(cmd))
        return

    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    (out_dir / "results").mkdir(exist_ok=True)
    (out_dir / "checkpoints").mkdir(exist_ok=True)
    (out_dir / "input").mkdir(exist_ok=True)
    (out_dir / "artifacts").mkdir(exist_ok=True)

    _write_env(out_dir / "logs" / "env.txt")
    _write_inputs(out_dir / "input" / "INPUTS.txt")
    _write_config(out_dir / "expriment_config.md", cmd, out_dir)

    log_path = out_dir / "logs" / "run.log"
    stdout_path = out_dir / "logs" / "stdout.log"
    start = datetime.now().isoformat(timespec="seconds")
    with open(log_path, "a") as log, open(stdout_path, "a") as out:
        log.write(f"\n=== EA v2 start {start} ===\n")
        log.flush()
        if FOREGROUND:
            subprocess.run(cmd, cwd=EA_DIR, stdout=out,
                           stderr=subprocess.STDOUT)
            print("Foreground run finished; log:", log_path)
            return
        proc = subprocess.Popen(cmd, cwd=EA_DIR, stdout=out,
                                stderr=subprocess.STDOUT,
                                start_new_session=True)

    (out_dir / "logs" / "run.pid").write_text(str(proc.pid))
    print("Experiment started")
    print("  PID     :", proc.pid)
    print("  Experiment dir:", out_dir)
    print("  Log          :", log_path)
    print("  stdout  :", stdout_path)
    print("  trace   :", out_dir / "results" / "trace.json")
    print("  Monitor      : tail -f", log_path)
    print("  Stop         : kill", proc.pid)
    print("  Resume       :", PYTHON, "-u", MAIN, "-o", out_dir, "--resume")


if __name__ == "__main__":
    main()