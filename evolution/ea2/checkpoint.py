

from __future__ import annotations

import logging
import os
import pickle
import random
from typing import Dict, Optional

import numpy as np

log = logging.getLogger("ea2.checkpoint")


def save(path: str, payload: Dict) -> None:
    
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    log.info("checkpoint saved: %s", path)


def load(path: str) -> Optional[Dict]:
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def capture_rng(rng=None) -> Dict:
    
    py = rng if rng is not None else random
    return {"python": py.getstate(), "numpy": np.random.get_state()}


def restore_rng(state: Dict, rng=None) -> None:
    
    py = rng if rng is not None else random
    if "python" in state:
        py.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])