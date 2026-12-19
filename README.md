# AMP-ADE

**Agent-driven diffusion–evolutionary framework for multi-objective antimicrobial peptide design.**

- **An LLM design agent** decides what counts as a chemically plausible, natural-looking peptide.
- **A conditional diffusion model** provides the generative prior over the peptide space.
- **Surrogate predictors** (toxicity, hemolysis, activity) score every candidate.

The loop alternates diffusion with an island-model evolutionary algorithm, so the search both explores the learned prior and exploits the space.

> Research code accompanying an ongoing study. Interfaces and defaults may still change.

## Paper

**An Agent-Driven Diffusion-Evolutionary Framework for Multi-objective Design of Antimicrobial Peptides**

- Venue: Engineering Applications of Artificial Intelligence (EAAI)
- Status: Submitted
- Date: December 2026

**DualFlow-AMP: De Novo Design of Antimicrobial Peptides via Dual-Guided Flow Matching on Protein Latent Space**

- Authors: 刘俊, 拓守恒
- DOI: [10.1007/s12539-026-00906-8](https://doi.org/10.1007/s12539-026-00906-8)

<img src="EA.png" alt="AMP-ADE framework overview" width="600">

## Highlights

| Component | What it does |
|---|---|
| Agent semantic filter | LLM pass-gate + 0–100 quality score; catches unnatural motifs that numeric filters miss |
| Reference-guided diffusion | each generation's Pareto elite conditions the next diffusion batch |
| Island model | multiple sub-populations with culling, crossover and stagnation-triggered exploration |
| Reproducibility | per-generation checkpoints (model, RNG, data order), atomic writes, resume from any run |

## Repository layout

```
AMP-ADE/
├── Agent/                    LLM design assistant and pipeline orchestration
├── Diffusion/                conditional diffusion model (inference)
├── evolution/                fixed-island evolutionary algorithm
├── HemoCLF/                  hemolysis classifier
├── ToxinCLF/                 toxicity classifier
└── Data/
    ├── AMP/AMP.fasta         diffusion training sequences (CD-HIT 80%)
    ├── Hemo/                 hemolysis classifier data
    └── Toxic/                toxicity classifier data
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
Model checkpoints are not included and should be placed under each module's
`checkpoints/` directory.

## Quick start

```bash
conda activate AMP-ADE

# 1) diffusion smoke test (requires DAMP checkpoints)
python Diffusion/test_generate.py -n 4 -s 20

# 2) one evolutionary run (20 generations, population 100)
python evolution/main.py -o runs/demo \
    --pop-size 100 --generations 20 --device cuda --seed 42

# 3) same run with the LLM semantic filter (requires API.key and prompt file)
python evolution/main.py -o runs/demo_agent \
    --pop-size 100 --generations 20 --device cuda --seed 42 \
    --user-intent "low toxicity, low hemolysis, natural-looking helical AMPs"

# 4) interactive design (multi-turn consultation → launch a run)
cd Agent && streamlit run app.py     # http://localhost:7861
```

Resume an interrupted run:

```bash
python evolution/main.py -o <run_dir> --resume        # from checkpoints/state.pkl
python evolution/main.py -o <run_dir> --auto-resume   # resume if a checkpoint exists
```

The LLM filter is enabled by `--user-intent "<description>"` and needs a DeepSeek key in `API.key` at the
repository root (or `--api-key-file`). Without `--user-intent` the stage is skipped entirely; a failed LLM
batch is passed through and logged rather than aborting the run.

## Outputs

```
<run_dir>/
├── results/
│   ├── generations.csv     per-generation summary
│   └── trace.json          per-generation island details
├── artifacts/run/final/
│   ├── solutions.csv       final sequences with ToxinCLF / HemoCLF / Activity scores
│   └── solutions.fasta     same sequences, scores in the headers
├── checkpoints/state.pkl   resumable state (model, RNG, data order)
└── logs/                   run log, stdout, agent feedback
```

## Reproducibility

Every run is self-contained: one directory holds the config (`expriment_config.md`), logs,
checkpoints, results and artifacts. Checkpoints are written atomically each generation and include
model state, optimizer-independent search state, and RNG streams, so `--resume` reproduces the
remaining trajectory. Long runs are expected to be launched detached (`nohup` / tmux), with the PID
recorded alongside the logs.

## Notes

- Some external predictor paths are absolute and must be adjusted for your machine
  (see `evolution/ea2/evaluator.py` and the `Diffusion` module).
- LLM prompts are not included; provide them via `AMP_ADE_PROMPT_DIR` (Agent) and
  `EA2_AGENT_PROMPT_FILE` (EA semantic filter).
- `API.key`, model checkpoints and experiment outputs are not meant to be committed.

## Citation

If you use this code, please cite:

```bibtex
@article{ampade,
  title   = {An Agent-Driven Diffusion-Evolutionary Framework for Multi-objective Design of Antimicrobial Peptides},
  author  = {TODO},
  journal = {Engineering Applications of Artificial Intelligence},
  year    = {2026}
}
```
