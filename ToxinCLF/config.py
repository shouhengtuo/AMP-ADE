

import argparse
import os
from dataclasses import dataclass, field
from typing import List, Tuple

_PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(_PROJ_ROOT, "Data", "Toxic")
ESM2_DIR = os.path.join(
    os.path.expanduser("~"),
    ".cache/huggingface/hub/models--facebook--esm2_t33_650M_UR50D/"
    "snapshots/08e4846e537177426273712802403f7ba8261b6c",
)


@dataclass
class ToxinConfig:
    

    
    data_dir: str = DATA_DIR
    out_dir: str = ""
    max_len: int = 40          
    esm2_max_len: int = 40     
    limit: int = 0             

    
    use_aac: bool = True
    use_grouped: bool = True
    use_dpc: bool = True
    use_pseaac: bool = True
    use_physchem: bool = True
    use_terminal: bool = True
    pseaac_lags: int = 30

    
    use_esm2: bool = True
    esm2_model: str = ESM2_DIR
    esm2_dim: int = 1280
    esm2_batch: int = 64
    esm2_pool: str = "attn"    

    
    use_cnn: bool = True

    
    branch_dim: int = 128      
    emb_dim: int = 64
    cnn_kernels: Tuple[int, ...] = (1, 3, 5, 7, 9)
    cnn_channels: int = 128
    cnn_blocks: int = 2
    mlp_hidden: int = 256
    esm2_heads: int = 4
    esm2_attn_layers: int = 1
    cnn_dropout: float = 0.0   
    hand_scale: str = "none"   
    fusion_mode: str = "three"  
    dropout: float = 0.45      

    
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 0.05   
    label_smoothing: float = 0.0   
    epochs: int = 50
    patience: int = 8          
    val_frac: float = 0.15
    seeds: List[int] = field(default_factory=lambda: [0, 1, 2])
    num_workers: int = 4
    device: str = "cuda"
    resume: bool = False
    feature_cache: str = ""    

    
    @property
    def use_hand(self) -> bool:
        return any([self.use_aac, self.use_grouped, self.use_dpc,
                    self.use_pseaac, self.use_physchem, self.use_terminal])

    def artifacts_dir(self) -> str:
        
        return os.path.join(self.out_dir, "artifacts")

    def cache_dir(self) -> str:
        
        return self.feature_cache or self.artifacts_dir()

    def subdirs(self) -> List[str]:
        return [os.path.join(self.out_dir, d) for d in
                ("logs", "checkpoints", "outputs", "results", "artifacts")]


def add_args(ap: argparse.ArgumentParser) -> argparse.ArgumentParser:
    
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-len", type=int, default=40)
    ap.add_argument("--esm2-max-len", type=int, default=40)
    ap.add_argument("--limit", type=int, default=0, help=">0: use first N rows only (smoke test)")
    ap.add_argument("--pseaac-lags", type=int, default=30)
    ap.add_argument("--esm2-model", default=None)
    ap.add_argument("--esm2-batch", type=int, default=64)
    ap.add_argument("--esm2-pool", choices=["attn", "mean"], default="attn")
    ap.add_argument("--branch-dim", type=int, default=128)
    ap.add_argument("--cnn-channels", type=int, default=128)
    ap.add_argument("--emb-dim", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.45)
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--esm2-heads", type=int, default=4)
    ap.add_argument("--esm2-attn-layers", type=int, default=1)
    ap.add_argument("--cnn-dropout", type=float, default=0.0)
    ap.add_argument("--hand-scale", choices=["zscore", "none"], default="none")
    ap.add_argument("--fusion", choices=["three", "shared"], default="three")
    ap.add_argument("--cnn-blocks", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--feature-cache", default="",
                    help="reuse feature cache directory from another run")
    for flag in ["no_aac", "no_grouped", "no_dpc", "no_pseaac",
                 "no_physchem", "no_terminal", "no_esm2", "no_cnn"]:
        ap.add_argument("--" + flag.replace("_", "-"), action="store_true")
    return ap


def from_args(args: argparse.Namespace) -> ToxinConfig:
    
    return ToxinConfig(
        data_dir=args.data_dir or DATA_DIR,
        out_dir=args.out_dir,
        max_len=args.max_len,
        esm2_max_len=args.esm2_max_len,
        limit=args.limit,
        use_aac=not args.no_aac,
        use_grouped=not args.no_grouped,
        use_dpc=not args.no_dpc,
        use_pseaac=not args.no_pseaac,
        use_physchem=not args.no_physchem,
        use_terminal=not args.no_terminal,
        use_esm2=not args.no_esm2,
        use_cnn=not args.no_cnn,
        pseaac_lags=args.pseaac_lags,
        esm2_model=args.esm2_model or ESM2_DIR,
        esm2_batch=args.esm2_batch,
        esm2_pool=args.esm2_pool,
        branch_dim=args.branch_dim,
        cnn_channels=args.cnn_channels,
        emb_dim=args.emb_dim,
        label_smoothing=args.label_smoothing,
        dropout=args.dropout,
        esm2_heads=args.esm2_heads,
        esm2_attn_layers=args.esm2_attn_layers,
        cnn_dropout=args.cnn_dropout,
        hand_scale=args.hand_scale,
        fusion_mode=args.fusion,
        cnn_blocks=args.cnn_blocks,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        epochs=args.epochs,
        patience=args.patience,
        val_frac=args.val_frac,
        seeds=[int(s) for s in args.seeds.split(",")],
        num_workers=args.num_workers,
        device=args.device,
        resume=args.resume,
        feature_cache=args.feature_cache,
    )