

from __future__ import annotations

import os
import sys
from typing import List, Optional

_GENERATOR = None


class DampGenerator:
    

    def __init__(self, device: str = "cuda", steps: int = 50,
                 interval_min: float = 0.0, interval_max: float = 0.2):
        import torch
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("diffusion model requires CUDA, but it is unavailable")
        root = os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))))
        if root not in sys.path:
            sys.path.insert(0, root)
        from Diffusion import DAMPGenerator

        self._impl = DAMPGenerator(
            device=device, num_sampling_steps=steps,
            interval_min=interval_min, interval_max=interval_max)

    def generate(self, n: int, reference: Optional[str] = None,
                 cfg_w: Optional[float] = None) -> List[str]:
        
        if n <= 0:
            return []
        kwargs = {"n_gen": n, "reference_sequence": reference}
        if cfg_w is not None:
            kwargs["cfg_w"] = float(cfg_w)
        try:
            seqs = self._impl.generate(**kwargs)
        except RuntimeError:
            raise
        except Exception as exc:                 
            raise RuntimeError(f"DAMP generation failed: {exc}") from exc
        return [s.strip().upper() for s in seqs if s]


def get_generator(cfg) -> DampGenerator:
    
    global _GENERATOR
    if _GENERATOR is None:
        _GENERATOR = DampGenerator(device=cfg.device)
    return _GENERATOR


def reset_generator() -> None:
    
    global _GENERATOR
    _GENERATOR = None