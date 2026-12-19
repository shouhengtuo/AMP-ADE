

import argparse
import dataclasses
import logging
import os
import sys
from typing import Dict, List

import numpy as np
import torch

_PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJ_ROOT not in sys.path:
    sys.path.insert(0, _PROJ_ROOT)

from ToxinCLF import ARCH_VERSION, DEFAULT_CHECKPOINT_DIR
from ToxinCLF.config import ToxinConfig
from ToxinCLF.data import AA20, clean_sequence
from ToxinCLF.esm2 import extract_esm2_tokens
from ToxinCLF.features import FeatureBuilder, encode_sequences
from ToxinCLF.model import build_model


def load_sequences(path: str) -> List[str]:
    
    seqs: List[str] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith(">") or line.startswith("#"):
                continue
            seqs.append(clean_sequence(line))
    return [s for s in seqs if len(s) >= 3 and set(s) <= AA20]


def cfg_from_checkpoint(raw: Dict) -> ToxinConfig:
    valid = {f.name for f in dataclasses.fields(ToxinConfig)}
    return ToxinConfig(**{k: v for k, v in raw.items() if k in valid})


def _load_cfg(ckpt_path: str) -> ToxinConfig:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if ckpt.get("arch_version") != ARCH_VERSION:
        raise SystemExit(
            f"[Error] {ckpt_path} is v{ckpt.get('arch_version')} checkpoint; "
            f"this code supports only v{ARCH_VERSION}; use legacy code for old models.")
    return cfg_from_checkpoint(ckpt["cfg"])


def predict_one(ckpt_path: str, cfg: ToxinConfig, hand: np.ndarray,
                seq_idx: np.ndarray, esm_tok: np.ndarray, esm_mask: np.ndarray,
                device: str) -> np.ndarray:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = build_model(cfg, hand_dim=hand.shape[1]).to(device).eval()
    model.load_state_dict(ckpt["model"])          
    probs = []
    with torch.no_grad():
        bs = 256
        for i in range(0, len(hand), bs):
            h = torch.as_tensor(hand[i:i + bs], dtype=torch.float32, device=device)
            s = torch.as_tensor(seq_idx[i:i + bs], dtype=torch.long, device=device)
            t = torch.as_tensor(esm_tok[i:i + bs], dtype=torch.float16, device=device)
            m = torch.as_tensor(esm_mask[i:i + bs], dtype=torch.bool, device=device)
            probs.append(torch.sigmoid(model(h, s, t, m)).cpu().numpy())
    return np.concatenate(probs)


def main() -> None:
    ap = argparse.ArgumentParser(description="ToxinCLF v2 inference")
    ap.add_argument("--fasta", required=True)
    ap.add_argument("--ckpt-dir", default=DEFAULT_CHECKPOINT_DIR,
                    help="checkpoint directory (default: ToxinCLF/checkpoints)")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")
    log = logging.getLogger("toxinclf.predict")

    device = ("cuda" if (args.device == "cuda" and torch.cuda.is_available())
              else "cpu")
    seeds = [int(x) for x in args.seeds.split(",")]
    seqs = load_sequences(args.fasta)
    log.info(f"Loaded sequences: {len(seqs)} (cleaned/invalid removed)")
    if not seqs:
        raise SystemExit("No usable sequences")

    first_ckpt = os.path.join(args.ckpt_dir, f"best_seed{seeds[0]}.pt")
    if not os.path.exists(first_ckpt):
        raise SystemExit(f"[Error] checkpoint not found: {first_ckpt}\n"
                         f"        check --ckpt-dir (default: {DEFAULT_CHECKPOINT_DIR})")
    cfg = _load_cfg(first_ckpt)

    builder = FeatureBuilder(cfg)
    hand = builder.transform_many(seqs)
    seq_idx = encode_sequences(seqs, cfg.max_len)
    if cfg.use_esm2:
        esm_tok, esm_mask = extract_esm2_tokens(
            seqs, cfg.esm2_model, device=device,
            batch_size=args.batch_size, max_len=cfg.esm2_max_len)
    else:
        esm_tok = np.zeros((len(seqs), 1, 1), dtype=np.float16)
        esm_mask = np.ones((len(seqs), 1), dtype=bool)

    per_seed: Dict[int, np.ndarray] = {}
    for s in seeds:
        ckpt = os.path.join(args.ckpt_dir, f"best_seed{s}.pt")
        per_seed[s] = predict_one(ckpt, cfg, hand, seq_idx, esm_tok,
                                  esm_mask, device)
        log.info(f"  seed{s}: done")

    stack = np.stack([per_seed[s] for s in per_seed], axis=0)
    mean, std = stack.mean(0), stack.std(0)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        header = ["SEQUENCE"] + [f"p_toxic_seed{s}" for s in per_seed]
        f.write(",".join(header + ["p_toxic_mean", "p_toxic_std"]) + "\n")
        for i, seq in enumerate(seqs):
            cells = [seq] + [f"{per_seed[s][i]:.6f}" for s in per_seed]
            cells += [f"{mean[i]:.6f}", f"{std[i]:.6f}"]
            f.write(",".join(cells) + "\n")

    log.info(f"Wrote: {args.out}")
    log.info(f"P(toxic) ensemble mean: min={mean.min():.4f} "
             f"median={np.median(mean):.4f} max={mean.max():.4f} "
             f"mean={mean.mean():.4f}")
    for thr in (0.5, 0.7, 0.9):
        log.info(f"  > {thr}: {int((mean > thr).sum())}/{len(mean)} sequences")


if __name__ == "__main__":
    main()