

import hashlib
import os
from typing import List, Tuple

import numpy as np
import torch

_CACHE_VERSION = "tok1"


def _cache_path(cache_dir: str, seqs: List[str], model_path: str,
                max_len: int) -> str:
    payload = "\n".join(seqs) + f"|{model_path}|{max_len}|{_CACHE_VERSION}"
    h = hashlib.sha256(payload.encode()).hexdigest()[:16]
    return os.path.join(cache_dir, f"esmtok_{h}.npz")


def mask_from_lengths(lengths: np.ndarray, max_len: int) -> np.ndarray:
    return np.arange(max_len)[None, :] < np.asarray(lengths)[:, None]


def extract_esm2_tokens(seqs: List[str], model_path: str,
                        device: str = "cuda", batch_size: int = 64,
                        max_len: int = 40) -> Tuple[np.ndarray, np.ndarray]:
    
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModel.from_pretrained(model_path).to(device).eval()
    hidden_dim = int(model.config.hidden_size)

    n = len(seqs)
    tokens = np.zeros((n, max_len, hidden_dim), dtype=np.float16)
    lengths = np.zeros(n, dtype=np.int32)
    with torch.no_grad():
        for i in range(0, n, batch_size):
            chunk = seqs[i:i + batch_size]
            enc = tok(chunk, return_tensors="pt", padding="max_length",
                      truncation=True, max_length=max_len,
                      return_attention_mask=True)
            enc = {k: v.to(device) for k, v in enc.items()}
            hidden = model(**enc).last_hidden_state          
            tokens[i:i + len(chunk)] = hidden.to(torch.float16).cpu().numpy()
            lengths[i:i + len(chunk)] = enc["attention_mask"].sum(1).cpu().numpy()

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return tokens, mask_from_lengths(lengths, max_len)


def load_or_extract(cache_dir: str, seqs: List[str], model_path: str,
                    device: str = "cuda", batch_size: int = 64,
                    max_len: int = 40) -> Tuple[np.ndarray, np.ndarray]:
    
    path = _cache_path(cache_dir, seqs, model_path, max_len)
    if os.path.exists(path):
        d = np.load(path, allow_pickle=True)
        return d["tokens"], d["mask"]

    tokens, mask = extract_esm2_tokens(seqs, model_path, device=device,
                                       batch_size=batch_size, max_len=max_len)
    os.makedirs(cache_dir, exist_ok=True)
    tmp = path + ".tmp.npz"
    np.savez(tmp, tokens=tokens, mask=mask)
    os.replace(tmp, path)
    return tokens, mask