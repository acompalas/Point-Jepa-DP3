from __future__ import annotations

"""
PointJEPAExtractor
------------------
A drop-in replacement for PointNetEncoderXYZ / PointNetEncoderXYZRGB inside
DP3Encoder.  It re-uses the tokenizer, positional encoding, and student
TransformerEncoder from a pretrained Point-JEPA Lightning checkpoint, then
projects the pooled patch tokens to the encoder_output_dim expected by DP3.

Interface contract (same as PointNetEncoderXYZ):
    input : (B, N, 3)  – xyz only; colour channels are ignored if present
    output: (B, out_channels)

Checkpoint key layout (PyTorch-Lightning saves under "state_dict"):
    positional_encoding.0.weight / .0.bias / .2.weight / .2.bias
    tokenizer.grouping.*
    tokenizer.embedding.*
    student.blocks.*
    student.norm.*
    (predictor.* and teacher.* are ignored)
"""

from typing import Literal
import torch
import torch.nn as nn
from termcolor import cprint

# ---------------------------------------------------------------------------
# These imports must resolve at runtime inside the dp3 conda env.
# Point-JEPA must be installed (pip install -e .) or on PYTHONPATH.
# ---------------------------------------------------------------------------
from pointjepa.modules.tokenizer import PointcloudTokenizer
from pointjepa.modules.transformer import TransformerEncoder


class PointJEPAExtractor(nn.Module):
    """
    Wraps the Point-JEPA context encoder for use as a DP3 point cloud extractor.

    Args:
        out_channels        : output feature dim (fed into DP3's diffusion backbone)
        ckpt_path           : path to a Point-JEPA Lightning .ckpt file
        freeze_encoder      : if True, tokenizer + encoder weights are frozen
        num_groups          : number of FPS groups (default 64, matching pretraining)
        group_size          : points per group   (default 32, matching pretraining)
        group_radius        : ball-query radius; None → kNN grouping
        encoder_dim         : token / embed dimension  (must match checkpoint)
        encoder_depth       : number of transformer blocks (must match checkpoint)
        encoder_heads       : attention heads            (must match checkpoint)
        pool                : how to collapse (G, D) patch tokens to a vector
                              "mean"     → mean pool   → (B, D)
                              "max"      → max pool    → (B, D)
                              "meanmax"  → cat(mean,max) → (B, 2*D)
    """

    def __init__(
        self,
        out_channels: int = 256,
        ckpt_path: str | None = None,
        freeze_encoder: bool = True,
        # tokenizer hyper-params – must match the checkpoint
        num_groups: int = 64,
        group_size: int = 32,
        group_radius: float | None = None,
        # encoder hyper-params – must match the checkpoint
        encoder_dim: int = 384,
        encoder_depth: int = 12,
        encoder_heads: int = 6,
        encoder_dropout: float = 0.0,
        encoder_attention_dropout: float = 0.05,
        encoder_drop_path_rate: float = 0.0,   # set to 0 for inference
        encoder_add_pos_at_every_layer: bool = True,
        # pooling strategy
        pool: Literal["mean", "max", "meanmax"] = "mean",
        # pass-through kwargs so Hydra cfg keys don't cause errors
        **kwargs,
    ):
        super().__init__()

        self.pool = pool
        jepa_out_dim = encoder_dim * 2 if pool == "meanmax" else encoder_dim

        # ------------------------------------------------------------------
        # 1.  Positional encoding MLP  (3 → 128 → encoder_dim)
        #     Matches PointJepa.__init__ exactly.
        # ------------------------------------------------------------------
        self.positional_encoding = nn.Sequential(
            nn.Linear(3, 128),
            nn.GELU(),
            nn.Linear(128, encoder_dim),
        )

        # ------------------------------------------------------------------
        # 2.  Tokenizer
        # ------------------------------------------------------------------
        self.tokenizer = PointcloudTokenizer(
            num_groups=num_groups,
            group_size=group_size,
            group_radius=group_radius,
            token_dim=encoder_dim,
        )

        # ------------------------------------------------------------------
        # 3.  Student encoder (context encoder)
        # ------------------------------------------------------------------
        import numpy as np
        dpr = [x.item() for x in torch.linspace(0, encoder_drop_path_rate, encoder_depth)]
        self.student = TransformerEncoder(
            embed_dim=encoder_dim,
            depth=encoder_depth,
            num_heads=encoder_heads,
            qkv_bias=True,
            drop_rate=encoder_dropout,
            attn_drop_rate=encoder_attention_dropout,
            drop_path_rate=dpr,
            add_pos_at_every_layer=encoder_add_pos_at_every_layer,
        )

        # ------------------------------------------------------------------
        # 4.  Load pretrained weights
        # ------------------------------------------------------------------
        if ckpt_path is not None:
            self._load_jepa_checkpoint(ckpt_path)
        else:
            cprint("[PointJEPAExtractor] No checkpoint provided – random init.", "yellow")

        # ------------------------------------------------------------------
        # 5.  Optionally freeze the backbone
        # ------------------------------------------------------------------
        if freeze_encoder:
            for p in self.positional_encoding.parameters():
                p.requires_grad_(False)
            for p in self.tokenizer.parameters():
                p.requires_grad_(False)
            for p in self.student.parameters():
                p.requires_grad_(False)
            cprint("[PointJEPAExtractor] Backbone frozen.", "cyan")
        else:
            cprint("[PointJEPAExtractor] Backbone NOT frozen – will finetune.", "yellow")

        # ------------------------------------------------------------------
        # 6.  Projection head  (jepa_out_dim → out_channels)
        #     Always trained from scratch.
        # ------------------------------------------------------------------
        self.projection = nn.Sequential(
            nn.Linear(jepa_out_dim, out_channels),
            nn.LayerNorm(out_channels),
        )

        cprint(
            f"[PointJEPAExtractor] pool={pool}  "
            f"jepa_dim={jepa_out_dim}  out_channels={out_channels}",
            "cyan",
        )

    # ------------------------------------------------------------------
    # Checkpoint loading
    # ------------------------------------------------------------------
    def _load_jepa_checkpoint(self, ckpt_path: str) -> None:
        cprint(f"[PointJEPAExtractor] Loading checkpoint: {ckpt_path}", "cyan")
        raw = torch.load(ckpt_path, map_location="cpu")

        # Lightning checkpoints store weights under "state_dict"
        if "state_dict" in raw:
            full_sd = raw["state_dict"]
        else:
            # plain torch.save of a state_dict
            full_sd = raw

        # Extract the three sub-dicts we care about
        def extract(prefix: str) -> dict:
            trimmed = {
                k[len(prefix):]: v
                for k, v in full_sd.items()
                if k.startswith(prefix)
            }
            if not trimmed:
                cprint(
                    f"[PointJEPAExtractor] WARNING: no keys found for prefix '{prefix}'",
                    "red",
                )
            return trimmed

        pe_sd  = extract("positional_encoding.")
        tok_sd = extract("tokenizer.")
        enc_sd = extract("student.")

        self.positional_encoding.load_state_dict(pe_sd,  strict=True)
        self.tokenizer.load_state_dict(tok_sd, strict=True)
        self.student.load_state_dict(enc_sd,   strict=True)

        cprint("[PointJEPAExtractor] Weights loaded successfully.", "cyan")

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def forward(self, points: torch.Tensor) -> torch.Tensor:
        """
        Args:
            points: (B, N, 3)  – only xyz is used; extra channels silently ignored
        Returns:
            (B, out_channels)
        """
        xyz = points[..., :3].float()   # ensure float32; drop colour if present

        # Tokenize: (B, G, encoder_dim),  (B, G, 3)
        tokens, centers = self.tokenizer(xyz)

        # Positional encoding: (B, G, encoder_dim)
        pos = self.positional_encoding(centers)

        # Transformer encoder: (B, G, encoder_dim)
        x = self.student(tokens, pos).last_hidden_state

        # Pool over patch dimension
        if self.pool == "mean":
            feat = x.mean(dim=1)                                        # (B, D)
        elif self.pool == "max":
            feat = x.max(dim=1).values                                  # (B, D)
        elif self.pool == "meanmax":
            feat = torch.cat([x.mean(dim=1), x.max(dim=1).values], dim=-1)  # (B, 2D)
        else:
            raise ValueError(f"Unknown pool mode: {self.pool}")

        # Project to DP3's expected output dim
        return self.projection(feat)                                     # (B, out_channels)
