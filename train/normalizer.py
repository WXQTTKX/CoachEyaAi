# train/normalizer.py
"""
序列归一化器

fit()   : 从训练集计算 mean/std，形状为 (D,)，在 T 维度上做统计
transform() : 对 (T, D) 或 (B, T, D) 做标准化
save() / load() : 持久化到 .pt，并嵌入 checkpoint
"""

from __future__ import annotations

import torch
from pathlib import Path


class SequenceNormalizer:

    def __init__(self):
        self.mean: torch.Tensor | None = None  # (D,)
        self.std: torch.Tensor | None = None  # (D,)

    # ------------------------------------------------------------------
    # fit
    # ------------------------------------------------------------------

    def fit(self, sequences: list[torch.Tensor]) -> "SequenceNormalizer":
        """
        sequences : list of (T_i, D)  —— 长度可以不同
        统计所有帧，得到全局 mean/std (D,)
        """
        all_frames = torch.cat(sequences, dim=0)  # (N_frames, D)

        self.mean = all_frames.mean(dim=0)  # (D,)
        self.std = all_frames.std(dim=0).clamp(min=1e-6)

        return self

    # ------------------------------------------------------------------
    # transform
    # ------------------------------------------------------------------

    def transform(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (T, D) 或 (B, T, D)
        return : 同形状，标准化后
        """
        if self.mean is None:
            raise RuntimeError("Normalizer not fitted. Call fit() first.")

        mean = self.mean.to(x.device)
        std = self.std.to(x.device)

        return (x - mean) / std

    # ------------------------------------------------------------------
    # 持久化
    # ------------------------------------------------------------------

    def state_dict(self) -> dict:
        return {"mean": self.mean, "std": self.std}

    def load_state_dict(self, d: dict) -> "SequenceNormalizer":
        self.mean = d["mean"]
        self.std = d["std"]
        return self

    def save(self, path: str | Path):
        torch.save(self.state_dict(), path)

    @classmethod
    def load(cls, path: str | Path) -> "SequenceNormalizer":
        d = torch.load(path, map_location="cpu")
        return cls().load_state_dict(d)