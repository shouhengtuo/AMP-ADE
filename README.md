# AMP-ADE — Antimicrobial Peptide Intelligent Design System

AMP-ADE (Agent-driven Diffusion-Evolutionary) is a **multi-source information fusion** framework for closed-loop multi-objective antimicrobial peptide (AMP) design, corresponding to the paper *"AMP-ADE: A Multi-Source Information Fusion Framework for Closed-Loop Multi-Objective Antimicrobial Peptide Design"* (Information Fusion, 2026).

The system integrates three heterogeneous information sources: **human knowledge priors** (Agent multi-agent system), **generative prior space** (DAMP conditional diffusion), and **biological surrogate feedback** (four predictive models), achieving multi-objective optimization through closed-loop evolution.

---

## 1. Framework Overview (Paper Algorithm 1)

```
Input:  User's input A, Surrogate predictors F, Generator Gθ, Max iterations T
Return: NDS(PT) — final Pareto-optimal AMPs

Phase 1 Initialization   Hb, Hp ← Agent(A)          → Agent/ (multi-agent system)
                         P0 ← Gθ(Hp)                → pipeline/initialize.py::stage_initialize
while t ≤ T:
  Phase 2 Elite Extraction
                         Ot ← EA_Ops(Pt−1)          → pipeline/mutate.py::stage_mutation_crossover
                         Vt ← F(Pt−1 ∪ Ot)          → pipeline/utils.py::eval_with_cache
                         Ft ← Filter(Vt, Hp)        → pipeline/utils.py::_filter_by_physchem
                         Et ← NDS(Ft)               → pipeline/pareto.py::stage_pareto_f1
  Phase 3 Latent Generation
                         Zphy, Zref ← Extract(Et)   → Diffusion/preprocessing/phychem.py + esm2.py
                         Pnew ← Gθ(Zphy, Zref)      → pipeline/diffusion.py::stage_diffusion_generate
  Phase 4 Population Update
                         P′ ← Filter(Pnew, Hp)      → pipeline/filters.py::stage_physchem_filter
                         P″ ← Agent_Filter(P′, Hb)  → pipeline/filters.py::agent_filter
                         S(P″) ← wᵀF(P″)            → pipeline/select.py::_weighted_score
                         Pt ← TopK(S(P″), S(Pt−1))  → pipeline/select.py::stage_weighted_select
```

Closed-loop core: the **Pareto elite set Et of each generation serves as the generation condition for the next round** (reference-guided generation), progressively shifting the candidate distribution toward the multi-objective optimum (paper Fig. 2).

---

## 2. Code Architecture

```
AMP-ADE/
├── Agent/                          Phase 1: Human knowledge priors (LLM multi-agent)
│   ├── agents/consultation.py      Design Consultation Agent (A1 clarify → A2 intent → A3 conditions)
│   ├── agents/orchestration.py     Constraint Orchestration Agent (B1 physchem → B2 knowledge → B3 children)
│   ├── planner.py                  Streaming orchestration (LangGraph)
│   ├── pipeline.py                 Pipeline (structured intent → EA subprocess)
│   ├── memory.py                   Shared Memory (SQLite)
│   └── app.py                      Streamlit frontend (port 7861)
│
├── Diffusion/                      Phase 3: Generative prior space (DAMP conditional diffusion, GPU)
│   ├── generator.py                DAMPGenerator — sole interface generate(n_gen, reference_sequence)
│   ├── model/damp_model.py         DualAMP Transformer (flow matching + AdaLN + Cross-Attention)
│   ├── model/denoiser.py           Denoiser (heun/euler + CFG guidance)
│   ├── preprocessing/phychem.py    8-dim physicochemical features (Zphy)
│   ├── preprocessing/esm2.py       ESM2 reference encoding (Zref)
│   └── checkpoints/                Model weights (~3.6G)
│
├── evolutionary-algorithm/         Phase 2/4: Closed-loop evolutionary optimization
│   ├── main.py                     Entry (stage 0 + iteration main loop)
│   ├── pipeline/
│   │   ├── initialize.py           Stage 0: P0 ← Gθ(Hp) + initial evaluation
│   │   ├── mutate.py               Ot ← EA_Ops(Pt−1) (5 operators + crossover + physchem filter)
│   │   ├── pareto.py               Et ← NDS(Ft) (non-dominated sorting)
│   │   ├── diffusion.py            Pnew ← Gθ(Zphy, Zref) (F1 as references)
│   │   ├── filters.py              Triple filtering: physchem → Agent → ESM2
│   │   ├── select.py               Pt ← TopK(wᵀF) + Hypervolume
│   │   └── utils.py                eval_with_cache / esm2_filter / stage_mic
│   ├── evaluation/                 Surrogate predictors F (ToxinPred3/HemoPI2/AMPLiT/GGN-ABPMIC)
│   ├── optimization/               non_dominated_sort + physchem constraints
│   ├── storage/                    Recording / report / checkpoint resume
│   └── utils/                      ESM2 embedding / sequence utilities
└── README.md
```

---

## 3. Core Modules

### 3.1 Multi-Agent System — `Agent/`

User requirements are converted into machine-readable constraints by the dual agents (paper Eq.2: `I(x) = {Ih, Ib} = {[Hb, Hp], [fact, ftox, fhem]}`):

| Step | Code | Output |
|------|------|--------|
| A1 Requirement clarification | `agents/consultation.py::clarify` | Conversational follow-up |
| A2 Intent generation | `agents/consultation.py::generate_user_intent` | Textual User Intent |
| A3 Condition planning | `agents/consultation.py::plan_conditions` | Structured Intent (8-dim conditions + thresholds + EA config) |
| Pipeline execution | `pipeline.py` | Structured intent → EA subprocess |

### 3.2 Conditional Diffusion Generator — `Diffusion/`

The generator builds a biologically plausible search subspace (paper Eq.4: `XAMP = {x | x = Gθ(ε, c), c = (cphys, Href)}`):

```python
from Diffusion import DAMPGenerator

gen = DAMPGenerator(device="cuda")
seqs = gen.generate(n_gen=50)                                # unconditional
seqs = gen.generate(n_gen=50,
                    reference_sequence="RGGRLCYCRRRFCVCVGR")  # reference-guided
```

Dual-source conditioning (paper Eq.12-14):
- **Physicochemical condition cphys** → AdaLN feature modulation (`model/damp_model.py::ConditionEmbedder`)
- **Reference representation Href** → Cross-Attention (`model/damp_model.py::CrossAttention`)

### 3.3 Evolutionary Optimization — `evolutionary-algorithm/`

**Stage 0 initialization** (`pipeline/initialize.py`):

```python
seqs = _damp_generator().generate(n_gen=cfg.init_n,
                                  reference_sequence=cfg.init_reference)
```

**Iteration loop** (`main.py`):

```python
# Phase 2 Elite extraction
all_new, kid_scores, ... = stage_mutation_crossover(P, raw_scores, cache, cfg, workdir)
f1_sequences, s2, r2 = stage_pareto_f1(P_before + all_new, scores, cfg)   # Et ← NDS

# Phase 3 Latent generation
diffusion_children, ... = stage_diffusion_generate(f1_sequences, origins, cfg)  # Pnew ← Gθ(Et)

# Phase 4 Population update
diff_eval, th, reports = filter_diffusion_children(children, cfg, ref_emb, th)  # Filter + Agent_Filter
diff_scores = eval_with_cache(diff_eval, ...)
P, s6, r6 = stage_weighted_select(P_before + diff_eval, scores, ...)            # Pt ← TopK(wᵀF)
```

**Triple filtering** (paper Phase 4 constraint screening):

| Filter | Code | Basis |
|--------|------|-------|
| ① Physchem | `filters.py::stage_physchem_filter` | Design preference Hp (explicit range hard constraints + σ default bounds) |
| ② Agent | `filters.py::agent_filter` | Biological knowledge Hb (secondary structure / positional risk / plausibility / intent / family, R1-R5) |
| ③ ESM2 | `utils.py::esm2_filter` | Reference homology distance (cosine threshold) |

**Multi-objective selection** (paper Eq.8: `Score(x) = Σ wm·f̃m(x)`, `select.py::_weighted_score`):
toxin + normalized HC50 + (1−activity) + optional MIC, weighted average → TopK for the next population.

### 3.4 Surrogate Predictors — `evaluation/`

| Surrogate (F) | Tool | Environment |
|---------------|------|-------------|
| Activity f1 | AMPLiT | `ampliT` conda env |
| Toxicity f2 | ToxiPred3 | `toxin_env` |
| Hemolysis f3 | HemoPI2 | `hemopi2` |
| MIC f4 | GGN-ABPMIC | `MIC_P` (`--eval-mic Sa/Ec/Pa`) |

---

## 4. Quick Start

```bash
conda activate AMP-ADE          # main environment

# ── 1. Diffusion generation test ──
cd Diffusion
python test_generate.py         # smoke test (both modes)

# ── 2. One-command full evolution (5 generations) ──
cd evolutionary-algorithm
python main.py -o evo_out --p1-generations 5 --p1-pop-size 200 --init-n 200 \
    --init-reference RGGRLCYCRRRFCVCVGR \
    --phychem-range "length=15,25;net_charge=2,7"

# ── 3. Multiple independent rounds ──
python main.py -o evo_round --rounds 5 --p1-generations 20

# ── 4. LLM chat interface ──
cd Agent
streamlit run app.py            # port 7861
```

---

## 5. Key Parameters

| Parameter | Default | Description |
|-----------|:-------:|-------------|
| `--init-reference` | — | Stage-0 reference sequence (None = unconditional; also the ESM2 filter anchor) |
| `--init-n` | pop_size | Initial generation count |
| `--p1-pop-size` | 200 | Population size |
| `--p1-generations` | 30 | Max iterations T |
| `--phychem-range` | — | Explicit physchem range (hard constraints): `length=15,25;net_charge=2,7` |
| `--phychem-sigma` | 2.0 | Default-bound σ for unspecified dimensions |
| `--diffusion-offspring` | auto | Children per F1 reference (ceil(pop/F1)) |
| `--n-per-operator` | 2 | Children per mutation operator per parent |
| `--active-proxies` | toxin,hemo,activity | Active surrogate models |
| `--eval-mic` | — | MIC species Sa/Ec/Pa |
| `--rounds` | 1 | Independent experiment rounds (output `_r1.._rN`) |
| `--resume` | false | Checkpoint resume |

---

## 6. Output Structure

```
evo_out/
├── gen_000/...                Per-generation data (initial/offspring/diffusion/combined/selected.csv/.fa)
├── final/                     Final results (solutions.csv/.fa, summary.json, evolution_report.json)
├── evolution.log              Per-generation log (distributions/operators/HV)
├── evolution_plots.png        Evolution trend plot
├── P_mic.csv                  MIC evaluation (only with --eval-mic)
└── checkpoint/                Resume checkpoint
```

---

## 7. Environment Dependencies

| Environment | Purpose |
|-------------|---------|
| `AMP-ADE` | Main runtime (EA/Diffusion/Agent, torch+transformers+pymoo) |
| `toxin_env` | ToxinPred3 |
| `hemopi2` | HemoPI2 |
| `ampliT` | AMPLiT (tensorflow) |
| `MIC_P` | GGN-ABPMIC |

⚠️ Hardcoded paths (modify when migrating, see `AGENTS.md`): conda paths (`evaluation/subprocess.py`), ESM2 model (`Diffusion/generator.py`), external tool directories.
⚠️ GPU required: diffusion/ESM2/MIC inference all need CUDA.
