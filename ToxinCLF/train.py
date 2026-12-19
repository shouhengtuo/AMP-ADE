

import argparse
import dataclasses
import hashlib
import json
import logging
import os
import random
import sys
import time
from typing import Dict, Tuple

import numpy as np
import torch
from torch.nn import BCEWithLogitsLoss
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Subset

_PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJ_ROOT not in sys.path:
    sys.path.insert(0, _PROJ_ROOT)

from ToxinCLF import ARCH_VERSION
from ToxinCLF.config import ToxinConfig, add_args, from_args
from ToxinCLF.data import (ToxinDataset, balanced_limit, load_toxic_dataset,
                           save_report, stratified_split)
from ToxinCLF.esm2 import load_or_extract
from ToxinCLF.features import FeatureBuilder, encode_sequences
from ToxinCLF.model import build_model

STD_FLOOR = 1e-2          





def setup_logger(path: str, name: str = "toxinclf") -> logging.Logger:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    log = logging.getLogger(name)
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s",
                            datefmt="%H:%M:%S")
    fh = logging.FileHandler(path, mode="a")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    log.addHandler(fh)
    log.addHandler(sh)
    return log


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_save(obj, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _worker_init(worker_id: int) -> None:
    s = torch.initial_seed() % (2 ** 32)
    np.random.seed(s)
    random.seed(s)


def _cache_path(cache_dir: str, kind: str, seqs, spec: str) -> str:
    payload = "\n".join(seqs) + "|" + spec
    h = hashlib.sha256(payload.encode()).hexdigest()[:16]
    return os.path.join(cache_dir, f"{kind}_{h}.npz")


def _cached_array(cache_dir: str, kind: str, seqs, spec: str,
                  compute) -> np.ndarray:
    
    path = _cache_path(cache_dir, kind, seqs, spec)
    if os.path.exists(path):
        return np.load(path, allow_pickle=True)["arr"]
    arr = compute()
    os.makedirs(cache_dir, exist_ok=True)
    tmp = path + ".tmp.npz"
    np.savez(tmp, arr=arr)
    os.replace(tmp, path)
    return arr





def binary_metrics(y_true, y_prob, threshold: float = 0.5) -> Dict:
    from sklearn.metrics import (accuracy_score, average_precision_score,
                                 confusion_matrix, f1_score,
                                 matthews_corrcoef, roc_auc_score)
    y = np.asarray(y_true).astype(int)
    p = np.asarray(y_prob, dtype=float)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "auroc": float(roc_auc_score(y, p)),
        "auprc": float(average_precision_score(y, p)),
        "acc": float(accuracy_score(y, pred)),
        "f1": float(f1_score(y, pred)),
        "mcc": float(matthews_corrcoef(y, pred)),
        "sensitivity": float(tp / (tp + fn)) if (tp + fn) else 0.0,
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "n": int(len(y)),
        "n_pos": int(y.sum()),
    }


def expected_calibration_error(y_true, y_prob, n_bins: int = 15) -> float:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_prob, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (p > edges[i]) & (p <= edges[i + 1])
        if m.sum() == 0:
            continue
        ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(ece)





def prepare_data(cfg: ToxinConfig, log: logging.Logger) -> Dict:
    train_seqs, train_y, test_seqs, test_y, report = load_toxic_dataset(cfg.data_dir)
    train_seqs, train_y = balanced_limit(train_seqs, train_y, cfg.limit)
    test_seqs, test_y = balanced_limit(test_seqs, test_y, cfg.limit)
    log.info(f"Data: train={len(train_seqs)} test={len(test_seqs)}")
    save_report(report, os.path.join(cfg.artifacts_dir(), "cleaning_report.json"))

    builder = FeatureBuilder(cfg)
    log.info(f"Handcrafted feature blocks: {builder.block_names} dim={builder.dim}")

    t0 = time.time()
    hand_tr = _cached_array(cfg.cache_dir(), "hand", train_seqs, builder.spec(),
                            lambda: builder.transform_many(train_seqs))
    hand_te = _cached_array(cfg.cache_dir(), "hand", test_seqs, builder.spec(),
                            lambda: builder.transform_many(test_seqs))
    log.info(f"Handcrafted features ready: train={hand_tr.shape} test={hand_te.shape} "
             f"({time.time() - t0:.1f}s)")

    seq_tr = encode_sequences(train_seqs, cfg.max_len)
    seq_te = encode_sequences(test_seqs, cfg.max_len)

    if cfg.use_esm2:
        t0 = time.time()
        log.info(f"ESM2 token extraction/load: train={len(train_seqs)} "
                 f"test={len(test_seqs)} max_len={cfg.esm2_max_len}")
        esm_tr, mask_tr = load_or_extract(
            cfg.cache_dir(), train_seqs, cfg.esm2_model, device=cfg.device,
            batch_size=cfg.esm2_batch, max_len=cfg.esm2_max_len)
        esm_te, mask_te = load_or_extract(
            cfg.cache_dir(), test_seqs, cfg.esm2_model, device=cfg.device,
            batch_size=cfg.esm2_batch, max_len=cfg.esm2_max_len)
        if esm_tr.shape[-1] != cfg.esm2_dim:
            raise ValueError(f"ESM2 dimension mismatch: cache {esm_tr.shape[-1]} != "
                             f"cfg.esm2_dim {cfg.esm2_dim}")
        log.info(f"ESM2 tokens ready: {esm_tr.shape} ({time.time() - t0:.1f}s)")
    else:
        esm_tr = np.zeros((len(train_seqs), 1, 1), dtype=np.float16)
        mask_tr = np.ones((len(train_seqs), 1), dtype=bool)
        esm_te = np.zeros((len(test_seqs), 1, 1), dtype=np.float16)
        mask_te = np.ones((len(test_seqs), 1), dtype=bool)

    
    if cfg.use_esm2:
        assert int(mask_tr.sum(1).min()) >= 2, "found a sequence with an all-empty mask"
        log.info(f"mask valid length min/median/max = "
                 f"{int(mask_tr.sum(1).min())}/"
                 f"{int(np.median(mask_tr.sum(1)))}/"
                 f"{int(mask_tr.sum(1).max())}")

    return {
        "train_seqs": train_seqs, "train_y": train_y,
        "test_seqs": test_seqs, "test_y": test_y,
        "hand_tr": hand_tr, "hand_te": hand_te,
        "seq_tr": seq_tr, "seq_te": seq_te,
        "esm_tr": esm_tr, "mask_tr": mask_tr,
        "esm_te": esm_te, "mask_te": mask_te,
        "hand_dim": builder.dim,
    }





class Trainer:

    def __init__(self, cfg: ToxinConfig, model, train_ds, val_ds, seed: int,
                 ckpt_best: str, ckpt_last: str, log: logging.Logger):
        self.cfg = cfg
        self.seed = seed
        self.log = log
        self.ckpt_best = ckpt_best
        self.ckpt_last = ckpt_last
        self.device = torch.device(
            "cuda" if (cfg.device == "cuda" and torch.cuda.is_available())
            else "cpu")
        set_seed(seed)
        self.model = model.to(self.device)
        self.train_loader = self._loader(train_ds, shuffle=True)
        self.val_loader = self._loader(val_ds, shuffle=False)
        self.opt = AdamW(self.model.parameters(), lr=cfg.lr,
                         weight_decay=cfg.weight_decay)
        self.sched = ReduceLROnPlateau(self.opt, mode="max", factor=0.5,
                                       patience=3)
        self.crit = BCEWithLogitsLoss()
        self.start_epoch = 0
        self.best = 0.0
        self.best_epoch = -1
        self.history = []

    def _loader(self, ds, shuffle: bool) -> DataLoader:
        g = torch.Generator()
        g.manual_seed(self.seed)
        return DataLoader(ds, batch_size=self.cfg.batch_size, shuffle=shuffle,
                          num_workers=self.cfg.num_workers,
                          pin_memory=(self.device.type == "cuda"),
                          generator=g, worker_init_fn=_worker_init)

    def _epoch(self, loader, train: bool):
        self.model.train(train)
        tot, n = 0.0, 0
        ys, ps = [], []
        for hand, seq_idx, esm_tok, esm_mask, y in loader:
            hand = hand.to(self.device)
            seq_idx = seq_idx.to(self.device)
            esm_tok = esm_tok.to(self.device)
            esm_mask = esm_mask.to(self.device)
            y = y.to(self.device)
            with torch.set_grad_enabled(train):
                logits = self.model(hand, seq_idx, esm_tok, esm_mask)
                if self.cfg.label_smoothing > 0:
                    t = self.cfg.label_smoothing
                    target = y * (1.0 - t) + (1.0 - y) * t
                else:
                    target = y
                loss = self.crit(logits, target)
            if train:
                self.opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                self.opt.step()
            tot += loss.item() * y.size(0)
            n += y.size(0)
            ys.append(y.detach().cpu().numpy())
            ps.append(torch.sigmoid(logits).detach().cpu().numpy())
        y_all = np.concatenate(ys)
        p_all = np.concatenate(ps)
        return tot / max(n, 1), binary_metrics(y_all, p_all), p_all, y_all

    def _rng_state(self) -> Dict:
        state = {"python": random.getstate(), "numpy": np.random.get_state(),
                 "torch": torch.get_rng_state()}
        if torch.cuda.is_available():
            state["cuda"] = torch.cuda.get_rng_state_all()
        return state

    def _save(self, path: str, epoch: int) -> None:
        atomic_save({
            "arch_version": ARCH_VERSION,
            "epoch": epoch,
            "model": self.model.state_dict(),
            "opt": self.opt.state_dict(),
            "sched": self.sched.state_dict(),
            "best": self.best,
            "best_epoch": self.best_epoch,
            "seed": self.seed,
            "cfg": dataclasses.asdict(self.cfg),
            "rng": self._rng_state(),
            "loader_gen": self.train_loader.generator.get_state(),
            "history": self.history,
        }, path)

    def maybe_resume(self) -> None:
        if not (self.cfg.resume and os.path.exists(self.ckpt_last)):
            return
        ckpt = torch.load(self.ckpt_last, map_location="cpu",
                          weights_only=False)
        if ckpt.get("arch_version") != ARCH_VERSION:
            raise ValueError(f"checkpoint architecture version mismatch: "
                             f"{ckpt.get('arch_version')} != {ARCH_VERSION}")
        self.model.load_state_dict(ckpt["model"])
        self.opt.load_state_dict(ckpt["opt"])
        self.sched.load_state_dict(ckpt["sched"])
        self.start_epoch = ckpt["epoch"] + 1
        self.best = ckpt["best"]
        self.best_epoch = ckpt["best_epoch"]
        self.history = ckpt["history"]
        random.setstate(ckpt["rng"]["python"])
        np.random.set_state(ckpt["rng"]["numpy"])
        torch.set_rng_state(ckpt["rng"]["torch"])
        if "cuda" in ckpt["rng"] and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(ckpt["rng"]["cuda"])
        if "loader_gen" in ckpt:
            self.train_loader.generator.set_state(ckpt["loader_gen"])
        self.log.info(f"resume seed{self.seed}: restored from ep{ckpt['epoch']} "
                      f"(best auprc={self.best:.4f} @ep{self.best_epoch})")

    def fit(self) -> Tuple[float, int, list]:
        no_improve = 0
        for epoch in range(self.start_epoch, self.cfg.epochs):
            t0 = time.time()
            tr_loss, tr_m, _, _ = self._epoch(self.train_loader, True)
            va_loss, va_m, _, _ = self._epoch(self.val_loader, False)
            self.sched.step(va_m["auprc"])
            hist = {"epoch": epoch, "train_loss": tr_loss, "val_loss": va_loss,
                    "val_auroc": va_m["auroc"], "val_auprc": va_m["auprc"],
                    "val_acc": va_m["acc"]}
            self.history.append(hist)
            self.log.info(
                f"seed{self.seed} ep{epoch:03d} tr_loss={tr_loss:.4f} "
                f"va_loss={va_loss:.4f} va_auroc={va_m['auroc']:.4f} "
                f"va_auprc={va_m['auprc']:.4f} va_acc={va_m['acc']:.4f} "
                f"({time.time() - t0:.1f}s)")
            if va_m["auprc"] > self.best:
                self.best, self.best_epoch, no_improve = va_m["auprc"], epoch, 0
                self._save(self.ckpt_best, epoch)
            else:
                no_improve += 1
            self._save(self.ckpt_last, epoch)
            if no_improve >= self.cfg.patience:
                self.log.info(f"seed{self.seed} early stop @ep{epoch} "
                              f"(best ep{self.best_epoch}, auprc={self.best:.4f})")
                break
        return self.best, self.best_epoch, self.history

    def evaluate(self, ds):
        loader = self._loader(ds, shuffle=False)
        _, metrics, p, y = self._epoch(loader, False)
        return metrics, p, y

    def load_best(self) -> None:
        if os.path.exists(self.ckpt_best):
            ckpt = torch.load(self.ckpt_best, map_location="cpu",
                              weights_only=False)
            self.model.load_state_dict(ckpt["model"])





def main() -> None:
    ap = argparse.ArgumentParser(description="ToxinCLF v2 training (three-branch fusion, toxicity)")
    add_args(ap)
    args = ap.parse_args()
    cfg = from_args(args)

    for d in cfg.subdirs():
        os.makedirs(d, exist_ok=True)
    log = setup_logger(os.path.join(cfg.out_dir, "logs", "run.log"))
    log.info("=" * 60)
    log.info(f"ToxinCLF v{ARCH_VERSION} training start out_dir={cfg.out_dir} "
             f"seeds={cfg.seeds}")
    log.info("Config: " + json.dumps({k: str(v) for k, v in
                                    dataclasses.asdict(cfg).items()},
                                   ensure_ascii=False))

    data = prepare_data(cfg, log)
    with open(os.path.join(cfg.artifacts_dir(), "feature_stats.json"), "w") as f:
        json.dump({"hand_dim": data["hand_dim"],
                   "hand_blocks": FeatureBuilder(cfg).block_names,
                   "seq_shape": list(data["seq_tr"].shape),
                   "esm_shape": list(data["esm_tr"].shape),
                   "max_len": cfg.max_len,
                   "cfg": {k: str(v) for k, v in
                           dataclasses.asdict(cfg).items()}},
                  f, ensure_ascii=False, indent=2)

    train_ds_all = ToxinDataset(data["hand_tr"], data["seq_tr"],
                                data["esm_tr"], data["mask_tr"],
                                data["train_y"])
    test_ds = ToxinDataset(data["hand_te"], data["seq_te"],
                           data["esm_te"], data["mask_te"],
                           data["test_y"])
    results = []

    for seed in cfg.seeds:
        log.info(f"--- seed {seed} ---")
        tr_idx, va_idx = stratified_split(data["train_y"], cfg.val_frac, seed)
        train_ds = Subset(train_ds_all, tr_idx.tolist())
        val_ds = Subset(train_ds_all, va_idx.tolist())

        
        
        hand = data["hand_tr"]
        if cfg.hand_scale == "zscore" and hand.shape[1] > 0:
            mean = hand[tr_idx].mean(0)
            std = hand[tr_idx].std(0)
        else:
            mean = np.zeros(hand.shape[1], dtype=np.float32)
            std = np.ones(hand.shape[1], dtype=np.float32)
        n_unscaled = int((std < STD_FLOOR).sum())
        std = np.where(std < STD_FLOOR, 1.0, std)
        log.info(f"seed{seed} handcrafted feature scaling: {cfg.hand_scale} "
                 f"(unscaled dims={n_unscaled}/{len(std)})")

        model = build_model(cfg, hand_dim=data["hand_dim"])
        model.set_hand_stats(mean, std)
        log.info(f"seed{seed} split: train={len(tr_idx)} val={len(va_idx)}")
        if std.size:
            log.info(f"seed{seed} hand_std range=[{std.min():.4g}, {std.max():.4g}]")

        trainer = Trainer(
            cfg, model, train_ds, val_ds, seed,
            os.path.join(cfg.out_dir, "checkpoints", f"best_seed{seed}.pt"),
            os.path.join(cfg.out_dir, "checkpoints", f"last_seed{seed}.pt"),
            log)
        trainer.maybe_resume()
        trainer.fit()
        trainer.load_best()

        va_m, _, _ = trainer.evaluate(val_ds)
        te_m, te_p, te_y = trainer.evaluate(test_ds)
        te_m["ece"] = expected_calibration_error(te_y, te_p)
        log.info(f"seed{seed} VAL  auroc={va_m['auroc']:.4f} "
                 f"auprc={va_m['auprc']:.4f}")
        log.info(f"seed{seed} TEST auroc={te_m['auroc']:.4f} "
                 f"auprc={te_m['auprc']:.4f} acc={te_m['acc']:.4f} "
                 f"f1={te_m['f1']:.4f} mcc={te_m['mcc']:.4f} "
                 f"ece={te_m['ece']:.4f}")
        results.append({"seed": seed, "val": va_m, "test": te_m})

        pred_path = os.path.join(cfg.out_dir, "outputs",
                                 f"test_predictions_seed{seed}.csv")
        with open(pred_path, "w", newline="") as f:
            f.write("SEQUENCE,prob_toxic,label\n")
            for s, p, y in zip(data["test_seqs"], te_p, te_y):
                f.write(f"{s},{p:.6f},{int(y)}\n")

    with open(os.path.join(cfg.out_dir, "results", "metrics.json"), "w") as f:
        json.dump({"arch_version": ARCH_VERSION, "n_seeds": len(results),
                   "results": results}, f, ensure_ascii=False, indent=2)

    if results:
        for key in ["auroc", "auprc", "acc", "f1", "mcc", "ece"]:
            vals = [r["test"][key] for r in results]
            log.info(f"TEST {key}: {np.mean(vals):.4f} ± {np.std(vals):.4f}")
    log.info("Training finished")


if __name__ == "__main__":
    main()