

from __future__ import annotations

import csv
import json
import logging
import os
import shutil
import subprocess
import tempfile
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

log = logging.getLogger("ea2.evaluator")

AA20 = set("ACDEFGHIKLMNPQRSTVWY")
_CONDA = "/home/tree/Documents/miniconda3"
_AMPLIT_DIR = "/home/tree/Work_area/AMPLiT"
_TOXINPRED3 = "/home/tree/Work_area/toxinpred3-main/toxinpred3.py"

_ESM_BATCH = 64
_CLF_BATCH = 256


def _project_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))))





class _Esm2Encoder:
    def __init__(self, model_path: str, device: str):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModel.from_pretrained(model_path).to(device).eval()
        self.dim = int(self.model.config.hidden_size)
        log.info("ESM2 loaded: %s (device=%s, dim=%d)",
                 os.path.basename(model_path), device, self.dim)

    def encode(self, seqs: Sequence[str], max_len: int):
        import torch
        n = len(seqs)
        tokens = np.zeros((n, max_len, self.dim), dtype=np.float16)
        mask = np.zeros((n, max_len), dtype=bool)
        with torch.no_grad():
            for i in range(0, n, _ESM_BATCH):
                chunk = list(seqs[i:i + _ESM_BATCH])
                enc = self.tok(chunk, return_tensors="pt",
                               padding="max_length", truncation=True,
                               max_length=max_len, return_attention_mask=True)
                enc = {k: v.to(self.device) for k, v in enc.items()}
                hidden = self.model(**enc).last_hidden_state
                tokens[i:i + len(chunk)] = hidden.half().cpu().numpy()
                mask[i:i + len(chunk)] = (
                    enc["attention_mask"].cpu().numpy().astype(bool))
        return tokens, mask


_ENCODERS: Dict[str, _Esm2Encoder] = {}


def _encoder(model_path: str, device: str) -> _Esm2Encoder:
    key = f"{model_path}|{device}"
    if key not in _ENCODERS:
        _ENCODERS[key] = _Esm2Encoder(model_path, device)
    return _ENCODERS[key]





class _Classifier:
    def __init__(self, kind: str, seeds: Sequence[int], device: str):
        import importlib
        import torch

        if kind not in ("toxin", "hemo"):
            raise ValueError(f"unknown proxy: {kind}")
        pkg = "ToxinCLF" if kind == "toxin" else "HemoCLF"
        root = _project_root()
        ckpt_dir = os.path.join(root, pkg, "checkpoints")

        first = os.path.join(ckpt_dir, f"best_seed{seeds[0]}.pt")
        if not os.path.exists(first):
            raise FileNotFoundError(f"{kind} weights not found: {first}")

        pred_mod = importlib.import_module(f"{pkg}.predict")
        feat_mod = importlib.import_module(f"{pkg}.features")
        model_mod = importlib.import_module(f"{pkg}.model")
        raw_cfg = torch.load(first, map_location="cpu",
                             weights_only=False)["cfg"]
        self.cfg = pred_mod.cfg_from_checkpoint(raw_cfg)
        self.builder = feat_mod.FeatureBuilder(self.cfg)
        self.encode_sequences = feat_mod.encode_sequences
        self.torch = torch
        self.device = device
        self.kind = kind

        self.models = []
        for seed in seeds:
            path = os.path.join(ckpt_dir, f"best_seed{seed}.pt")
            if not os.path.exists(path):
                continue
            model = model_mod.build_model(self.cfg,
                                          hand_dim=self.builder.dim)
            state = torch.load(path, map_location="cpu",
                               weights_only=False)["model"]
            model.load_state_dict(state)
            self.models.append(model.to(device).eval())
        if not self.models:
            raise RuntimeError(f"{kind}: no usable checkpoint")

        self.encoder = _encoder(self.cfg.esm2_model, device)
        log.info("%s ready: %d seeds, params=%.2fM", kind, len(self.models),
                 sum(p.numel() for p in self.models[0].parameters()) / 1e6)

    def predict(self, seqs: Sequence[str]) -> List[float]:
        import torch
        n = len(seqs)
        out = np.zeros(n, dtype=np.float64)
        with torch.no_grad():
            for start in range(0, n, _CLF_BATCH):
                chunk = list(seqs[start:start + _CLF_BATCH])
                m = len(chunk)
                hand = self.builder.transform_many(chunk)
                seq_idx = self.encode_sequences(chunk, self.cfg.max_len)
                if self.cfg.use_esm2:
                    tokens, mask = self.encoder.encode(
                        chunk, self.cfg.esm2_max_len)
                else:
                    tokens = np.zeros((m, 1, 1), dtype=np.float16)
                    mask = np.ones((m, 1), dtype=bool)

                h = torch.as_tensor(hand, dtype=torch.float32,
                                    device=self.device)
                s = torch.as_tensor(seq_idx, dtype=torch.long,
                                    device=self.device)
                t = torch.as_tensor(tokens, dtype=torch.float16,
                                    device=self.device)
                mk = torch.as_tensor(mask, dtype=torch.bool,
                                     device=self.device)

                probs = [torch.sigmoid(model(h, s, t, mk)).cpu().numpy()
                         for model in self.models]
                out[start:start + m] = np.mean(probs, axis=0)
        return out.tolist()





_AMPLIT_WORKER = r'''
import argparse, csv, os, sys, warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
from Bio import SeqIO
import numpy as np
import tensorflow as tf
tf.get_logger().setLevel("ERROR")

AMPLIT_DIR = "/home/tree/Work_area/AMPLiT"
sys.path.insert(0, AMPLIT_DIR)
from utils1 import Phos1, getMatrixLabelFingerprint
from gensim.models import KeyedVectors

AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {a: i for i, a in enumerate(AA_ORDER)}
VEC, WIN = 100, 50
MODELS = [os.path.join(AMPLIT_DIR, "Model", f"{m}.h5") for m in ["G1", "G2", "G3"]]
W2V = KeyedVectors.load_word2vec_format(
    os.path.join(AMPLIT_DIR, "word2vec11.bin"), binary=True)


def load_models():
    d1, d2, d3 = (WIN, 20), (WIN, VEC), (91, 17)
    out = []
    for w in MODELS:
        m, _ = Phos1(2, 9, d1, d2, d3, d3, d3, d3, "RandomUniform",
                     9, 16, 15, 75, 15, 0, 0, 0, 16, 1, 16, 0.2, 0.2, 1e-6)
        m.load_weights(w)
        out.append(m)
    return out


def encode(seqs):
    n = len(seqs)
    x1 = np.zeros((n, WIN, 20), np.float32)
    x2 = np.zeros((n, WIN, VEC), np.float32)
    pad = -10 ** (-100000)
    for i, s in enumerate(seqs):
        for t, a in enumerate(s[:WIN]):
            if a in AA_TO_IDX:
                x1[i, t, AA_TO_IDX[a]] = 1.0
            if a in W2V:
                x2[i, t] = W2V[a]
        for t in range(len(s[:WIN]), WIN):
            x2[i, t] = pad
    x3 = np.zeros((n, 91, 17), np.float32)
    try:
        tmp = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "_phys.csv")
        with open(tmp, "w", newline="") as f:
            csv.writer(f).writerows(["1", s] for s in seqs)
        x3 = getMatrixLabelFingerprint(tmp, 91).astype(np.float32)
        os.remove(tmp)
    except Exception:
        pass
    return x1, x2, x3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-i", "--input", required=True)
    ap.add_argument("-o", "--output", required=True)
    a = ap.parse_args()
    seqs = [str(r.seq).strip().upper() for r in SeqIO.parse(a.input, "fasta")]
    models = load_models()
    x1, x2, x3 = encode(seqs)
    pred = np.mean([m.predict([x1, x2, x3], verbose=0)[:, 1]
                    for m in models], axis=0)
    with open(a.output, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Sequence", "AMPLiT_Score"])
        for s, p in zip(seqs, pred):
            w.writerow([s, f"{p:.6f}"])


if __name__ == "__main__":
    main()
'''


def _run(cmd: str, cwd: str, timeout: int = 1800) -> Tuple[int, str]:
    env = {**os.environ, "TRANSFORMERS_VERBOSITY": "error"}
    try:
        proc = subprocess.run(cmd, shell=True, executable="/bin/bash",
                              cwd=cwd, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True,
                              timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        log.warning("command timed out: %s", cmd[:100])
        return -1, "timeout"
    if proc.returncode != 0:
        log.warning("command failed rc=%d: %s\n%s", proc.returncode,
                    cmd[:100], proc.stderr.strip()[-500:])
    return proc.returncode, proc.stderr


def _conda(env: str, cmd: str) -> str:
    return f"{_CONDA}/bin/conda run -n {env} {cmd}"


def _write_fasta(seqs: Sequence[str], path: str) -> None:
    with open(path, "w") as f:
        for i, seq in enumerate(seqs):
            f.write(f">seq_{i}\n{seq}\n")


def evaluate_ampliT(seqs: Sequence[str], workdir: str) -> Dict[str, float]:
    
    if not seqs:
        return {}
    os.makedirs(workdir, exist_ok=True)
    fasta = os.path.join(workdir, "amplit_input.fa")
    out_csv = os.path.join(workdir, "amplit_out.csv")
    worker = os.path.join(workdir, "_amplit_worker.py")
    if os.path.exists(out_csv):
        os.remove(out_csv)
    _write_fasta(seqs, fasta)
    with open(worker, "w") as f:
        f.write(_AMPLIT_WORKER)
    _run(_conda("ampliT", f"python3 {worker} -i {fasta} -o {out_csv}"),
         cwd=workdir)
    if not os.path.exists(out_csv):
        return {}
    scores = {}
    with open(out_csv) as f:
        for row in csv.DictReader(f):
            seq = row.get("Sequence", "").strip().upper()
            try:
                scores[seq] = float(row["AMPLiT_Score"])
            except (KeyError, TypeError, ValueError):
                continue
    return scores


def evaluate_toxinpred3(seqs: Sequence[str], workdir: str) -> Dict[str, float]:
    if not seqs:
        return {}
    seqs = list(dict.fromkeys(seqs))
    os.makedirs(workdir, exist_ok=True)
    fasta = os.path.join(workdir, "toxin_input.fa")
    out_csv = os.path.join(workdir, "toxin_out.csv")
    raw_csv = os.path.join(workdir, "toxin_raw.csv")
    for path in (out_csv, raw_csv):
        if os.path.exists(path):
            os.remove(path)
    _write_fasta(seqs, fasta)
    id_to_seq = {f"seq_{i}": s for i, s in enumerate(seqs)}
    _run(_conda("toxin_env",
                f"python3 {_TOXINPRED3} -i {fasta} -o {raw_csv} -m 2 -d 2"),
         cwd=workdir)
    if not os.path.exists(raw_csv):
        return {}
    scores = {}
    with open(raw_csv, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sid = (row.get("Subject") or "").strip()
            seq = id_to_seq.get(sid) or (row.get("Sequence") or "").strip().upper()
            if not seq:
                continue
            try:
                scores[seq] = float(row.get("Hybrid Score", 0.5))
            except (TypeError, ValueError):
                continue
    return scores


def evaluate_hemopi2(seqs: Sequence[str], workdir: str) -> Dict[str, float]:
    if not seqs:
        return {}
    seqs = list(dict.fromkeys(seqs))
    os.makedirs(workdir, exist_ok=True)
    fasta = os.path.join(workdir, "hemo_input.fa")
    out_csv = os.path.join(workdir, "hemo_out.csv")
    raw = os.path.join(workdir, "outfile.csv")
    for path in (out_csv, raw):
        if os.path.exists(path):
            os.remove(path)
    _write_fasta(seqs, fasta)
    id_to_seq = {f"seq_{i}": s for i, s in enumerate(seqs)}
    _run(_conda("hemopi2",
                f"hemopi2_regression -i {fasta} -wd {workdir} -o outfile.csv"),
         cwd=workdir)
    if not os.path.exists(raw):
        return {}
    shutil.move(raw, out_csv)
    scores = {}
    with open(out_csv, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sid = (row.get("SeqID") or row.get("Subject") or "").strip()
            seq = id_to_seq.get(sid) or (row.get("Sequence") or "").strip().upper()
            if not seq:
                continue
            for col in ("HC50(μM)", "HC50", "HC"):
                if col in row:
                    try:
                        scores[seq] = float(row[col])
                        break
                    except (TypeError, ValueError):
                        continue
    return scores





class Evaluator:
    

    def __init__(self, cfg, workdir: str):
        self.cfg = cfg
        self.workdir = workdir
        self.device = cfg.device
        if self.device == "cuda":
            import torch
            if not torch.cuda.is_available():
                log.warning("CUDA unavailable; local CLF falling back to CPU")
                self.device = "cpu"
        self.active = list(cfg.active_proxies)
        self._clf: Dict[str, _Classifier] = {}
        self._cache: Dict[str, Dict[str, float]] = {}
        self._tmp = tempfile.mkdtemp(prefix="ea2_eval_", dir=workdir)
        self.loaded_from_disk = False

    
    def _classifier(self, kind: str) -> _Classifier:
        if kind not in self._clf:
            self._clf[kind] = _Classifier(kind, self.cfg.clf_seeds,
                                          self.device)
        return self._clf[kind]

    
    def load_cache(self) -> None:
        if not self.cfg.cache_file:
            return
        path = os.path.join(self.workdir, self.cfg.cache_file)
        if not os.path.exists(path):
            return
        with open(path) as f:
            data = json.load(f)
        self._cache.update({k: {kk: float(vv) for kk, vv in v.items()}
                            for k, v in data.items()})
        self.loaded_from_disk = True
        log.info("evaluation cache loaded: %d entries", len(self._cache))

    def save_cache(self) -> None:
        if not self.cfg.cache_file:
            return
        path = os.path.join(self.workdir, self.cfg.cache_file)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self._cache, f, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)

    
    def score(self, seqs: Sequence[str]) -> Dict[str, Dict[str, float]]:
        seqs = list(dict.fromkeys(seqs))
        valid = [s for s in seqs if set(s) <= AA20 and len(s) >= 3]
        invalid = [s for s in seqs if s not in set(valid)]
        missing = [s for s in valid if s not in self._cache]
        if missing:
            t0 = time.time()
            row: Dict[str, Dict[str, float]] = {s: {} for s in missing}
            if "toxin" in self.active:
                vals = self._classifier("toxin").predict(missing)
                for s, v in zip(missing, vals):
                    row[s]["toxin"] = float(min(max(v, 0.0), 1.0))
            if "hemo" in self.active:
                vals = self._classifier("hemo").predict(missing)
                for s, v in zip(missing, vals):
                    row[s]["hemo"] = float(min(max(v, 0.0), 1.0))
            if "activity" in self.active:
                vals = evaluate_ampliT(missing, self._tmp)
                for s in missing:
                    row[s]["activity"] = float(vals.get(s, 1.0))
            for s in missing:
                self._cache[s] = row[s]
            log.info("evaluated %d new sequences (%.1fs)", len(missing),
                     time.time() - t0)

        for s in invalid:
            self._cache[s] = {k: 1.0 for k in self.active}
        return {s: dict(self._cache[s]) for s in seqs if s in self._cache}

    @property
    def cache(self) -> Dict[str, Dict[str, float]]:
        return self._cache

    def load_cache_dict(self, data: Dict[str, Dict[str, float]]) -> None:
        self._cache.update({k: {kk: float(vv) for kk, vv in v.items()}
                            for k, v in data.items()})

    def close(self) -> None:
        shutil.rmtree(self._tmp, ignore_errors=True)





def final_rescore(seqs: Sequence[str], workdir: str,
                  which: Sequence[str]) -> Dict[str, Dict[str, float]]:
    
    seqs = list(dict.fromkeys(seqs))
    out: Dict[str, Dict[str, float]] = {s: {} for s in seqs}
    tmp = tempfile.mkdtemp(prefix="ea2_rescore_", dir=workdir)
    try:
        if "toxin" in which:
            t0 = time.time()
            vals = evaluate_toxinpred3(seqs, tmp)
            for s, v in vals.items():
                if s in out:
                    out[s]["toxinpred3"] = float(v)
            log.info("rescore ToxinPred3: %d/%d (%.1fs)", len(vals),
                     len(seqs), time.time() - t0)
        if "hemo" in which:
            t0 = time.time()
            vals = evaluate_hemopi2(seqs, tmp)
            for s, v in vals.items():
                if s in out:
                    out[s]["hemopi2_hc50"] = float(v)
            log.info("rescore HemoPI2: %d/%d (%.1fs)", len(vals),
                     len(seqs), time.time() - t0)
        if "activity" in which:
            t0 = time.time()
            vals = evaluate_ampliT(seqs, tmp)
            for s, v in vals.items():
                if s in out:
                    out[s]["amplit"] = float(v)
            log.info("rescore AMPLiT: %d/%d (%.1fs)", len(vals),
                     len(seqs), time.time() - t0)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return out