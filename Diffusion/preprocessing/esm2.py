

from typing import Optional

import torch
from transformers import AutoModel, AutoTokenizer


class ESM2Embedder:
    

    def __init__(self, max_len: int = 50, device: str = "cuda:0",
                 model_path: Optional[str] = None, use_fp16: bool = False):
        self.max_len = max_len
        self.device = device
        self.use_fp16 = use_fp16
        if model_path is None:
            raise ValueError("model_path is required (ESM2 model directory)")
        print(f"[ESM2] Loading model: {model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModel.from_pretrained(model_path)
        if use_fp16:
            self.model = self.model.half()
        self.model = self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def get_embedding(self, seq: str) -> torch.Tensor:
        
        encoded = self.tokenizer(
            seq,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=self.max_len,
            return_attention_mask=True,
        )
        encoded = {k: v.to(self.device) for k, v in encoded.items()}
        outputs = self.model(**encoded)
        embeddings = outputs.last_hidden_state.float().cpu()[0]
        attention_mask = encoded["attention_mask"].cpu()[0]
        valid = embeddings[attention_mask == 1]
        final = torch.zeros((self.max_len, embeddings.shape[1]),
                            dtype=torch.float32)
        actual_len = min(valid.shape[0], self.max_len)
        final[:actual_len] = valid[:actual_len]
        return final
