# train/temporal_gru.py

import torch
import torch.nn as nn


class GRURepRegressor(nn.Module):
    """
    输入:  (B, T, D)  —— 一个batch的深蹲rep序列
    输出:  (B, 6)     —— [total_score, depth, symmetry, stability, tempo, risk]

    分数范围:
        total_score / depth / symmetry / stability / tempo : 0 ~ 100
        risk                                               : 0 ~ 1
    """

    OUTPUT_KEYS = ["total_score", "depth", "symmetry", "stability", "tempo", "risk"]

    def __init__(
            self,
            input_dim: int = 66,
            hidden_dim: int = 128,
            num_layers: int = 2,
            dropout: float = 0.3,
    ):
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # ── 输入投影（可选，先做一次线性升维，让GRU学更丰富的特征）
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )

        # ── 时序编码器
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # ── 回归头：前5个分数 0~100，最后一个 risk 0~1
        self.head_scores = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 5),  # total / depth / symmetry / stability / tempo
        )

        self.head_risk = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid(),  # risk ∈ [0, 1]
        )

    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (B, T, D)
        return : (B, 6)
        """
        # 投影
        x = self.input_proj(x)  # (B, T, hidden_dim)

        # GRU —— 取最后一帧的隐状态
        _, h = self.gru(x)  # h: (num_layers, B, hidden_dim)
        feat = h[-1]  # (B, hidden_dim)  取最顶层

        # 回归
        scores = self.head_scores(feat) * 100  # 原始 → 0~100
        risk = self.head_risk(feat)  # 0~1

        return torch.cat([scores, risk], dim=-1)  # (B, 6)

    # ------------------------------------------------------------------

    def predict_dict(self, x: torch.Tensor) -> dict:
        """
        便捷接口：单条推理，返回 key→float 的 dict。
        x : (T, D) 或 (1, T, D)
        """
        if x.dim() == 2:
            x = x.unsqueeze(0)

        self.eval()
        with torch.no_grad():
            out = self.forward(x).squeeze(0).tolist()

        return dict(zip(self.OUTPUT_KEYS, out))