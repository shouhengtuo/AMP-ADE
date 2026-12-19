

from typing import List, Tuple

import torch
import torch.nn as nn





class MultiScaleConv(nn.Module):
    

    def __init__(self, in_ch: int, out_ch: int,
                 kernels: Tuple[int, ...], dropout: float):
        super().__init__()
        self.convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(in_ch, out_ch, k, padding=k // 2),
                nn.BatchNorm1d(out_ch),
                nn.GELU(),
                nn.Dropout(dropout),
            ) for k in kernels
        ])

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        return [conv(x) for conv in self.convs]


class FuseBlock(nn.Module):
    

    def __init__(self, in_ch: int, out_ch: int, n_scales: int,
                 dropout: float):
        super().__init__()
        self.fuse = nn.Sequential(
            nn.Conv1d(in_ch * n_scales, out_ch, 1),
            nn.BatchNorm1d(out_ch),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, xs: List[torch.Tensor]) -> torch.Tensor:
        return self.fuse(torch.cat(xs, dim=1))


class CNNBranch(nn.Module):
    

    def __init__(self, vocab: int = 21, emb_dim: int = 64,
                 kernels: Tuple[int, ...] = (1, 3, 5, 7, 9),
                 channels: int = 128, blocks: int = 2,
                 out_dim: int = 256, dropout: float = 0.3,
                 pad_id: int = 20):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb_dim, padding_idx=pad_id)
        self.stem = nn.Sequential(
            nn.Conv1d(emb_dim, channels, 3, padding=1),
            nn.BatchNorm1d(channels),
            nn.GELU(),
        )
        self.scales = MultiScaleConv(channels, channels, kernels, dropout)
        self.fuses = nn.ModuleList([
            FuseBlock(channels, channels, len(kernels), dropout)
            for _ in range(max(blocks - 1, 0))
        ])
        pool_dim = channels * len(kernels) * 2
        self.head = nn.Sequential(
            nn.Linear(pool_dim, out_dim),
            nn.GELU(),
            nn.LayerNorm(out_dim),      
        )

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.emb(idx).transpose(1, 2)          
        x = self.stem(x)                           
        for fuse in self.fuses:
            x = fuse(self.scales(x))
        scales = self.scales(x)                    
        pooled = torch.cat([
            torch.cat([s.amax(dim=2), s.mean(dim=2)], dim=1) for s in scales
        ], dim=1)                                  
        return self.head(pooled)





class FeatureMLP(nn.Module):
    

    def __init__(self, in_dim: int, hidden: int = 256,
                 out_dim: int = 256, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, out_dim),
            nn.GELU(),
            nn.LayerNorm(out_dim),      
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)





class AttentionPool(nn.Module):
    

    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, dim))
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        q = self.query.expand(x.size(0), -1, -1)
        h, _ = self.attn(q, x, x, key_padding_mask=~mask, need_weights=False)
        return self.norm(h.squeeze(1))


class ESM2Branch(nn.Module):
    

    def __init__(self, in_dim: int = 1280, dim: int = 256, heads: int = 4,
                 attn_layers: int = 1, dropout: float = 0.1,
                 pool: str = "attn"):
        super().__init__()
        if pool not in ("attn", "mean"):
            raise ValueError(f"unknown ESM2 pooling mode: {pool}")
        self.pool_mode = pool
        self.proj = nn.Sequential(
            nn.Linear(in_dim, dim),
            nn.LayerNorm(dim),
            nn.Dropout(dropout),
        )
        self.encoder = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=dim, nhead=heads, dim_feedforward=2 * dim,
                dropout=dropout, activation="gelu", batch_first=True,
                norm_first=True)
            for _ in range(max(attn_layers, 0))
        ])
        self.pool = (AttentionPool(dim, heads) if pool == "attn"
                     else nn.LayerNorm(dim))
        self.out = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.LayerNorm(dim),          
            nn.Dropout(dropout),
        )

    def forward(self, tok: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = self.proj(tok.float())                         
        for layer in self.encoder:
            x = layer(x, src_key_padding_mask=~mask)
        if self.pool_mode == "attn":
            h = self.pool(x, mask)
        else:
            m = mask.unsqueeze(-1).float()
            h = (x * m).sum(1) / m.sum(1).clamp(min=1.0)
            h = self.pool(h)
        return self.out(h)





class ToxinNet(nn.Module):
    

    def __init__(self, cfg, hand_dim: int):
        super().__init__()
        self.fusion_mode = cfg.fusion_mode
        self.use_cnn = cfg.use_cnn
        shared = cfg.fusion_mode == "shared"
        if shared and not (cfg.use_hand and cfg.use_esm2):
            raise ValueError("fusion=shared requires both handcrafted features and ESM2")
        self.use_hand = cfg.use_hand and not shared
        self.use_esm2 = cfg.use_esm2 and not shared
        if not (self.use_cnn or shared or self.use_hand or self.use_esm2):
            raise ValueError("at least one branch must be enabled")

        d = cfg.branch_dim
        if cfg.use_hand:
            
            self.register_buffer("hand_mean", torch.zeros(hand_dim))
            self.register_buffer("hand_std", torch.ones(hand_dim))
        if shared:
            self.shared_branch = FeatureMLP(
                hand_dim + cfg.esm2_dim, cfg.mlp_hidden, d, cfg.dropout)
        else:
            if self.use_hand:
                self.hand_branch = FeatureMLP(hand_dim, cfg.mlp_hidden, d,
                                              cfg.dropout)
            if self.use_esm2:
                self.esm_branch = ESM2Branch(
                    in_dim=cfg.esm2_dim, dim=d, heads=cfg.esm2_heads,
                    attn_layers=cfg.esm2_attn_layers,
                    dropout=cfg.dropout, pool=cfg.esm2_pool)
        if self.use_cnn:
            self.cnn_branch = CNNBranch(
                emb_dim=cfg.emb_dim, kernels=tuple(cfg.cnn_kernels),
                channels=cfg.cnn_channels, blocks=cfg.cnn_blocks,
                out_dim=d, dropout=cfg.cnn_dropout, pad_id=20)

        n_branch = int(self.use_cnn) + (
            1 if shared else int(self.use_hand) + int(self.use_esm2))
        self.fusion = nn.Sequential(
            nn.Linear(n_branch * d, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d, 1),
        )

    @torch.no_grad()
    def set_hand_stats(self, mean, std) -> None:
        
        if not hasattr(self, "hand_mean"):
            return
        self.hand_mean.copy_(torch.as_tensor(mean, dtype=self.hand_mean.dtype))
        self.hand_std.copy_(torch.as_tensor(std, dtype=self.hand_std.dtype))

    def forward(self, hand: torch.Tensor, seq_idx: torch.Tensor,
                esm_tok: torch.Tensor, esm_mask: torch.Tensor) -> torch.Tensor:
        feats = []
        if self.use_cnn:
            feats.append(self.cnn_branch(seq_idx))
        if self.fusion_mode == "shared":
            m = esm_mask.unsqueeze(-1).float()
            esm_mean = (esm_tok.float() * m).sum(1) / m.sum(1).clamp(min=1.0)
            x = torch.cat([(hand - self.hand_mean) / self.hand_std, esm_mean],
                          dim=1)
            feats.append(self.shared_branch(x))
        else:
            if self.use_hand:
                x = (hand - self.hand_mean) / self.hand_std
                feats.append(self.hand_branch(x))
            if self.use_esm2:
                feats.append(self.esm_branch(esm_tok, esm_mask))
        return self.fusion(torch.cat(feats, dim=1)).squeeze(1)


def build_model(cfg, hand_dim: int) -> ToxinNet:
    return ToxinNet(cfg, hand_dim)