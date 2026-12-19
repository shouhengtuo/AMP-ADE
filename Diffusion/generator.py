#!/usr/bin/env python3


import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .model.back_to_acid import EnhancedBackAcidModel
from .model.denoiser import Denoiser
from .preprocessing.esm2 import ESM2Embedder
from .preprocessing.normalizer import AMPFeatureNormalizer
from .preprocessing.phychem import compute_phychem_features

FEATURE_COLUMNS = [
    "Sequence_Length",
    "Net_Charge",
    "Charge_Density",
    "GRAVY",
    "Hydrophobic_Moment",
    "Aromatic_Ratio",
    "Proline_Ratio",
    "Glycine_Ratio",
]

_FEATURE_ALIASES = {
    "Sequence_Length": "Sequence_Length", "length": "Sequence_Length",
    "Net_Charge": "Net_Charge", "net_charge": "Net_Charge",
    "Charge_Density": "Charge_Density", "charge_density": "Charge_Density",
    "GRAVY": "GRAVY", "gravy": "GRAVY",
    "Hydrophobic_Moment": "Hydrophobic_Moment", "hydrophobic_moment": "Hydrophobic_Moment",
    "hydro_moment": "Hydrophobic_Moment",
    "Aromatic_Ratio": "Aromatic_Ratio", "aromatic": "Aromatic_Ratio",
    "Proline_Ratio": "Proline_Ratio", "proline": "Proline_Ratio",
    "Glycine_Ratio": "Glycine_Ratio", "glycine": "Glycine_Ratio",
}

_ALIAS_TO_FEATURE = {k.lower(): v for k, v in _FEATURE_ALIASES.items()}

_DEFAULT_CONDITION = {
    "Sequence_Length": 19.0,
    "Net_Charge": 3.5,
    "Charge_Density": 0.184,
    "GRAVY": -0.2,
    "Hydrophobic_Moment": 0.375,
    "Aromatic_Ratio": 0.053,
    "Proline_Ratio": 0.105,
    "Glycine_Ratio": 0.105,
}



_PLACEHOLDER_INDEX = 5

_DEFAULT_ESM_MODEL_PATH = os.path.join(
    os.path.expanduser("~"),
    ".cache/huggingface/hub/models--facebook--esm2_t33_650M_UR50D/"
    "snapshots/08e4846e537177426273712802403f7ba8261b6c",
)


class DAMPGenerator:
    

    def __init__(
        self,
        device: Optional[str] = None,
        seq_len: int = 50,
        sampling_method: str = "heun",
        num_sampling_steps: int = 20,
        cfg_w: float = 1.0,
        interval_min: float = 0.0,
        interval_max: float = 1.0,
        denoiser_ckpt: Optional[str] = None,
        bta_ckpt: Optional[str] = None,
        normalizer_path: Optional[str] = None,
        stats_path: Optional[str] = None,
        esm_model_path: Optional[str] = None,
    ):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.seq_len = seq_len
        self._esm_model_path = esm_model_path or _DEFAULT_ESM_MODEL_PATH

        _here = os.path.dirname(os.path.abspath(__file__))
        self._denoiser_ckpt = denoiser_ckpt or os.path.join(
            _here, "checkpoints", "checkpoint-phychem-hom.pth")
        self._bta_ckpt = bta_ckpt or os.path.join(
            _here, "checkpoints", "checkpoint_bta.pth")
        self._normalizer_path = normalizer_path or os.path.join(
            _here, "checkpoints", "phychem_normalizer.pkl")
        self._stats_path = stats_path or os.path.join(
            _here, "data", "all_embedding_statistic.pth")

        self._sampling_method = sampling_method
        self._num_sampling_steps = num_sampling_steps
        self._cfg_w = cfg_w
        self._interval_min = float(interval_min)
        self._interval_max = float(interval_max)
        
        
        self._verbose = os.environ.get(
            "DAMP_VERBOSE", "0").strip().lower() in ("1", "true", "yes", "on")
        self.args = None
        self._num_features = 8
        self._loaded = False
        self._model = None
        self._bta = None
        self._normalizer = None
        self._global_stats = None
        self._esm = None
        self._last_ppl = None

    def load(self) -> None:
        
        if self._loaded:
            return
        for path, name in [
            (self._denoiser_ckpt, "Denoiser checkpoint"),
            (self._bta_ckpt, "BTA checkpoint"),
            (self._normalizer_path, "Normalizer"),
        ]:
            if not os.path.exists(path):
                raise FileNotFoundError(f"{name} not found: {path}")

        print("[DAMP] Loading checkpoint...")
        checkpoint = torch.load(self._denoiser_ckpt, map_location="cpu",
                                weights_only=False)
        state = checkpoint["model"]
        ck_args = checkpoint.get("args", None)

        
        model_name = str(getattr(ck_args, "model", "DAMP_B_768"))
        
        self._num_features = int(state["net.y_embedder.null_token"].numel())

        
        self.args = _make_args(
            model=model_name,
            seq_len=self.seq_len,
            num_features=self._num_features,
            sampling_method=self._sampling_method,
            num_sampling_steps=self._num_sampling_steps,
            noise_scale=float(getattr(ck_args, "noise_scale", 1.0)),
            t_eps=float(getattr(ck_args, "t_eps", 5e-2)),
            P_mean=float(getattr(ck_args, "P_mean", -0.8)),
            P_std=float(getattr(ck_args, "P_std", 0.8)),
            cfg_w=self._cfg_w,
            interval_min=self._interval_min,
            interval_max=self._interval_max,
        )

        
        stats = getattr(ck_args, "global_stats", None)
        if stats is None:
            if not os.path.exists(self._stats_path):
                raise FileNotFoundError(
                    "Global stats not found: checkpoint has no global_stats and "
                    f"{self._stats_path} does not exist")
            stats = torch.load(self._stats_path, map_location="cpu", weights_only=False)
        self._global_stats = stats

        self._model = Denoiser(self.args).to(self.device)
        self._model.verbose = self._verbose
        self._model.load_state_dict(state)
        self._model.eval()

        self._bta = EnhancedBackAcidModel()
        self._bta.to(self.device)
        bta_ckpt = torch.load(self._bta_ckpt, map_location=self.device,
                              weights_only=False)
        self._bta.load_state_dict(bta_ckpt["model_state_dict"])
        self._bta.eval()

        self._normalizer = AMPFeatureNormalizer.load(self._normalizer_path)
        self._loaded = True
        print(f"[DAMP] Model loaded (arch={model_name}, "
              f"num_features={self._num_features}, "
              f"noise_scale={self.args.noise_scale}, t_eps={self.args.t_eps}, "
              f"steps={self.args.num_sampling_steps}, "
              f"guidance_interval=[{self.args.interval_min:g}, "
              f"{self.args.interval_max:g}]).")

    def _load_esm(self) -> None:
        
        if self._esm is not None:
            return
        self._esm = ESM2Embedder(
            max_len=self.seq_len,
            device=self.device,
            model_path=self._esm_model_path,
            use_fp16=False,
        )

    def _extract_family_embedding(self, ref_seq: str) -> torch.Tensor:
        
        self._load_esm()
        emb = self._esm.get_embedding(ref_seq)  
        return emb.unsqueeze(0).to(self.device)

    def _normalize_family(self, emb: torch.Tensor) -> torch.Tensor:
        
        mean = self._global_stats["mean"].to(emb.device, dtype=emb.dtype)  
        std = self._global_stats["std"].to(emb.device, dtype=emb.dtype)  
        return (emb - mean) / std

    @staticmethod
    def _normalize_condition(condition: Optional[Dict]) -> Optional[List[float]]:
        
        if not condition:
            return None
        values = []
        for feat in FEATURE_COLUMNS:
            val = condition.get(feat)
            if val is None:
                val = next(
                    (v for k, v in condition.items()
                     if _ALIAS_TO_FEATURE.get(k.lower(), "") == feat),
                    None,
                )
            if val is None:
                val = _DEFAULT_CONDITION[feat]
            values.append(float(val))
        return values

    def generate(
        self,
        n_gen: int = 100,
        reference_sequence: Optional[str] = None,
        family_embedding: Optional[torch.Tensor] = None,
        _condition: Optional[Dict] = None,
        cfg_w: Optional[float] = None,
    ) -> List[str]:
        
        if not self._loaded:
            self.load()
        w = self._cfg_w if cfg_w is None else float(cfg_w)

        if reference_sequence and len(reference_sequence) >= 5:
            cond_values = self._normalize_condition(
                _condition or compute_phychem_features(reference_sequence))
            cond_df = pd.DataFrame([cond_values], columns=FEATURE_COLUMNS)
            cond_np = self._normalizer.transform(cond_df)        
            if self._num_features > cond_np.shape[1]:
                
                cond_np = np.insert(cond_np, _PLACEHOLDER_INDEX, 0.0, axis=1)
            condition_t = torch.Tensor(cond_np).expand(n_gen, -1).to(self.device)

            if family_embedding is not None:
                family_emb = family_embedding.to(self.device)
                if family_emb.ndim == 2:
                    family_emb = family_emb.unsqueeze(0)
            else:
                family_emb = self._extract_family_embedding(reference_sequence)
            
            family_emb = self._normalize_family(family_emb)
            family_emb = family_emb.expand(n_gen, -1, -1).to(self.device)
        else:
            condition_t = self._model.net.y_embedder.null_token.unsqueeze(0).expand(  
                n_gen, -1).to(self.device)
            family_emb = self._model.net.f_embedder.null_token.unsqueeze(0).expand(  
                n_gen, -1, -1).to(self.device)

        global_mean = self._global_stats["mean"].to(self.device)  
        global_std = self._global_stats["std"].to(self.device)  

        with torch.no_grad():
            x_emb = self._model.generate(condition_t, family_emb, cfg_w=w)  
            x_emb = x_emb * global_std + global_mean
            logits = self._bta(x_emb.to(self.device))  
            sequences = self._bta.back_to_acid(logits)  

        ppl = self._compute_perplexity(logits)
        unique = list(dict.fromkeys(s for s in sequences if s))
        self._last_ppl = ppl
        if self._verbose:
            print(f"[DAMP] Generated {len(unique)} unique sequences "
                  f"(raw={len(sequences)}, w={w:g}). PPL={ppl:.2f}")
        return unique

    @staticmethod
    def _compute_perplexity(logits: torch.Tensor) -> float:
        log_probs = F.log_softmax(logits, dim=-1)
        token_ids = logits.argmax(dim=-1)
        selected = log_probs.gather(-1, token_ids.unsqueeze(-1)).squeeze(-1)
        return float(torch.exp(-selected.mean()).cpu().item())


def _make_args(model="DAMP_B_768", seq_len=50, num_features=8, sampling_method="heun",
               num_sampling_steps=20, noise_scale=1.0, t_eps=5e-2,
               P_mean=-0.8, P_std=0.8, cfg_w=1.0,
               interval_min=0.0, interval_max=1.0):
    class _Args:
        pass

    args = _Args()
    args.model = model  
    args.seq_len = seq_len  
    args.embeddings_dim = 1280  
    args.num_features = num_features  
    args.pretrain = False  
    args.P_mean = P_mean  
    args.P_std = P_std  
    args.noise_scale = noise_scale  
    args.t_eps = t_eps  
    args.sampling_method = sampling_method  
    args.num_sampling_steps = num_sampling_steps  
    args.cfg_w = cfg_w  
    args.interval_min = interval_min  
    args.interval_max = interval_max  
    return args
