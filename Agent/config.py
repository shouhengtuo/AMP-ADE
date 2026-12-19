import os
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_PROMPT_DIR = Path(os.environ.get("AMP_ADE_PROMPT_DIR", str(_PROJECT_ROOT / "prompts")))

DEEPSEEK_API_KEY_PATH = _PROJECT_ROOT / "API.key"
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-v4-flash"

CONDA_BASE = "/home/tree/Documents/miniconda3"
EA_ENV = "AMP-ADE"


def load_api_key() -> str:
    if DEEPSEEK_API_KEY_PATH.exists():
        with open(DEEPSEEK_API_KEY_PATH, "r", encoding="utf-8") as f:
            return f.read().strip()
    raise ValueError("API key not found: create API.key in the project root")


def load_prompt(name: str) -> str:
    path = _PROMPT_DIR / f"{name}.txt"
    if not path.exists():
        raise FileNotFoundError(f"Prompt file not found: {path}")
    return path.read_text(encoding="utf-8")


SERVER_HOST = "0.0.0.0"
SERVER_PORT = 7861

DEFAULT_PIPELINE_CONFIG = {
    "design_mode": "reference",
    "ned_config": {
        "reference": "",
        "threshold": 0.25,
    },
    "phychem_config": {
        "range": "",
    },
    "generation_config": {
        "evo_generations": 3,
        "pop_size": 20,
        "mutation_prob": 0.25,
        "n_per_operator": 2,
        "diffusion_offspring": None,
        "replenish_max_iter": 2,
        "llm_batch_size": 25,
        "weights": {"toxin": 1.0,
                    "hemo": 1.0,
                    "activity": 1.0},
        "stage_detail": "sample",
        "ea_timeout": 7200,
    },
    "explanation": "",
}
