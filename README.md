# AMP-ADE

**Agent-driven diffusion–evolutionary framework for multi-objective antimicrobial peptide design.**

- **An LLM design agent** decides what counts as a chemically plausible, natural-looking peptide.
- **A conditional diffusion model** provides the generative prior over the peptide space.
- **Surrogate predictors** (toxicity, hemolysis, activity) score every candidate.

The loop alternates diffusion with an island-model evolutionary algorithm, so the search both explores the learned prior and exploits the space.

> Research code accompanying an ongoing study. Interfaces and defaults may still change.

## Highlights

| Component | What it does |
|---|---|
| Agent semantic filter | LLM pass-gate + 0–100 quality score; catches unnatural motifs that numeric filters miss |
| Reference-guided diffusion | each generation's Pareto elite conditions the next diffusion batch |
| Island model | multiple sub-populations with culling, crossover and stagnation-triggered exploration |
| Constraint chain | hard physicochemical bounds → normalized edit distance → semantic review |
| Reproducibility | per-generation checkpoints (model, RNG, data order), atomic writes, resume from any run |

## Repository layout

```
AMP-ADE/
├── evolutionary-algorithm/    
├── Diffusion/                  
├── Agent/                      
├── ToxinCLF/ HemoCLF/              
├── scripts/                    
├── experiments/                                
└── docs/                       
```

## Installation

The pipeline expects a main environment plus helper environments for the activity and external predictors:

| Environment | Purpose |
|---|---|
| `AMP-ADE` | main: EA + Diffusion + Agent (PyTorch, transformers, Streamlit) |
| `ampliT` | AMPLiT activity predictor (TensorFlow, runs as a subprocess) |
| `toxin_env` / `hemopi2` | external evaluation only (ToxinPred3 / HemoPI2) |

```bash
conda create -n AMP-ADE python=3.13
conda activate AMP-ADE
pip install torch transformers streamlit langchain-core langchain-openai \
            pandas numpy matplotlib biopython gensim python-Levenshtein statsmodels
```

Requirements: CUDA-capable GPU (diffusion sampling and ESM2 inference), ≥ 8 GB VRAM.
Model checkpoints go under `Diffusion/checkpoints/` (distributed separately; see Releases).

## Quick start

```bash
conda activate AMP-ADE

# 1) smoke test: unconditional sampling, 4 sequences
python analysis/generation/generate_uncond_damp.py \
    --out-dir /tmp/ampade_smoke --n 4 --batch-size 4 --seed 42

# 2) one evolutionary run (20 generations, population 100)
python evolutionary-algorithm-v2/main.py -o runs/demo \
    --pop-size 100 --generations 20 --device cuda --seed 42

# 3) same run with the LLM semantic filter (requires API.key)
python evolutionary-algorithm-v2/main.py -o runs/demo_agent \
    --pop-size 100 --generations 20 --device cuda --seed 42 \
    --user-intent "low toxicity, low hemolysis, natural-looking helical AMPs"

# 4) interactive design (multi-turn consultation → launch a run)
cd Agent && streamlit run app.py     # http://localhost:7861
```

`run.sh` bundles the full paper configuration (weights, CFG schedule, nED schedule, agent prompt)
and launches it detached; edit the interpreter path at the top before using it elsewhere.

Resume an interrupted run:

```bash
python evolutionary-algorithm-v2/main.py -o <run_dir> --resume        # from checkpoints/state.pkl
python evolutionary-algorithm-v2/main.py -o <run_dir> --auto-resume   # resume if a checkpoint exists
```

The LLM filter is enabled by `--user-intent "<description>"` and needs a DeepSeek key in `API.key` at the
repository root (or `--api-key-file`). Without `--user-intent` the stage is skipped entirely; a failed LLM
batch is passed through and logged rather than aborting the run.

## Outputs

```
<run_dir>/
├── gen_000/ ... gen_NNN/   per-generation candidates (csv / fasta) and scores
├── final/solutions.csv     final sequences with ToxinCLF / HemoCLF / AMPLiT scores
├── final/solutions.fasta   same sequences, scores in the headers
├── checkpoints/state.pkl   resumable state (model, RNG, data order)
├── logs/                   per-generation log, agent feedback, stdout
└── evolution_plots.png     fitness / objective trends
```

## Evaluation protocol

Internal surrogates drive the search:

| Objective | Source | Direction |
|---|---|---|
| toxicity | ToxinCLF P(toxic) | lower is better |
| hemolysis | HemoCLF P(hemolytic) | lower is better |
| activity | AMPLiT P(AMP) | higher is better |


## Reproducibility

Every run is self-contained: one directory holds the config (`expriment_config.md`), logs,
checkpoints, results and artifacts. Checkpoints are written atomically each generation and include
model state, optimizer-independent search state, and RNG streams, so `--resume` reproduces the
remaining trajectory. Long runs are expected to be launched detached (`nohup` / tmux), with the PID
recorded alongside the logs.

## Notes

- Some external predictor paths are absolute and must be adjusted for your machine
  (see `ea2/evaluator.py` and the `Diffusion` module).
- `API.key`, model checkpoints and experiment outputs are not meant to be committed.

## Citation

If you use this code, please cite:

```bibtex
@article{ampade,
  title   = {AMP-ADE: Agent-driven diffusion-evolutionary design of antimicrobial peptides},
  author  = {TODO},
  journal = {TODO},
  year    = {TODO}
}
```
