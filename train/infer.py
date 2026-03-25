# train/infer.py
"""
支持多动作类型的 GRU 推理模块。

用法：
    from train.infer import infer_rep

    # 深蹲（默认）
    scores, state = infer_rep(rep_sample)
    scores, state = infer_rep(rep_sample, action='squat')

    # 保加利亚蹲
    scores, state = infer_rep(rep_sample, action='bulgarian')

CLI：
    python -m train.infer --input rep.json --output state.json --action bulgarian
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from train.state_builder import build_state
from train.feature_loader import load_rep_sequence_from_dict
from train.temporal_gru import GRURepRegressor


# ═══════════════════════════════════════════════════════════════════════
# 常量
# ═══════════════════════════════════════════════════════════════════════

BASE_DIR     = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent

OUTPUT_KEYS = ["total_score", "depth", "symmetry", "stability", "tempo", "risk"]

# 动作 → 模型文件名映射（新增动作只需在这里添加一行）
ACTION_MODEL_MAP: dict[str, str] = {
    "squat":     "rep_gru.pt",
    "bulgarian": "bulgarian_gru.pt",
    "deadlift":  "deadlift_gru.pt",
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ═══════════════════════════════════════════════════════════════════════
# 模型注册表（懒加载，首次调用时加载，之后复用）
# ═══════════════════════════════════════════════════════════════════════

class _ModelRegistry:
    """
    按需加载并缓存各动作的 GRU 模型。
    避免模块级强制加载所有模型（某些模型文件可能还不存在）。
    """

    def __init__(self):
        self._cache: dict[str, dict] = {}   # action → {model, mean, std, max_len}

    def get(self, action: str) -> dict:
        if action in self._cache:
            return self._cache[action]

        filename = ACTION_MODEL_MAP.get(action)
        if filename is None:
            raise ValueError(
                f"Unknown action '{action}'. "
                f"Supported: {list(ACTION_MODEL_MAP.keys())}"
            )

        model_path = PROJECT_ROOT / "models" / filename
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")

        ckpt = torch.load(model_path, map_location=device)

        model = GRURepRegressor(
            input_dim=ckpt["input_dim"],
            hidden_dim=ckpt["hidden_dim"],
            num_layers=ckpt.get("num_layers", 2),
        )
        model.load_state_dict(ckpt["model"])
        model.to(device)
        model.eval()

        entry = {
            "model":   model,
            "mean":    ckpt["mean"].to(device),
            "std":     ckpt["std"].to(device),
            "max_len": ckpt.get("max_len", 100),
        }
        self._cache[action] = entry
        print(f"[infer] loaded model for action='{action}': {model_path.name}")
        return entry


_registry = _ModelRegistry()


# ═══════════════════════════════════════════════════════════════════════
# 序列对齐（与训练完全一致）
# ═══════════════════════════════════════════════════════════════════════

def _align(seq: torch.Tensor, max_len: int) -> torch.Tensor:
    T, D = seq.shape
    if T == max_len:
        return seq
    if T > max_len:
        idx = torch.linspace(0, T - 1, max_len).long()
        return seq[idx]
    pad = torch.zeros(max_len - T, D)
    return torch.cat([seq, pad], dim=0)


# ═══════════════════════════════════════════════════════════════════════
# 推理函数
# ═══════════════════════════════════════════════════════════════════════

def infer_rep(
    rep_sample: dict,
    action: str = "squat",
) -> tuple[dict, dict]:
    """
    对单个 rep 做 GRU 推理。

    Parameters
    ----------
    rep_sample : dict
        包含 "sequence" 字段的 dict，格式与训练数据相同。
        也可以直接传入含 "meta.action" 字段的完整 JSON，
        此时 action 参数会被 meta.action 覆盖。
    action : str
        动作类型，默认 'squat'。
        支持的值见 ACTION_MODEL_MAP。

    Returns
    -------
    scores : dict   {total_score, depth, symmetry, stability, tempo, risk}
    state  : dict   build_state() 的输出（供 Agent 使用）
    """
    # 如果 rep_sample 里有 meta.action，优先使用
    meta_action = rep_sample.get("meta", {}).get("action")
    if meta_action and meta_action in ACTION_MODEL_MAP:
        action = meta_action

    # 加载对应模型（懒加载）
    entry   = _registry.get(action)
    model   = entry["model"]
    mean    = entry["mean"]
    std     = entry["std"]
    max_len = entry["max_len"]

    # 序列处理
    seq = load_rep_sequence_from_dict(rep_sample)   # (T, D)
    seq = _align(seq, max_len)                      # (max_len, D)
    seq = (seq.to(device) - mean) / std             # 归一化
    seq = seq.unsqueeze(0)                          # (1, max_len, D)

    with torch.no_grad():
        output = model(seq)                         # (1, 6)

    output = output.squeeze(0).cpu().tolist()
    scores = dict(zip(OUTPUT_KEYS, output))
    state  = build_state(scores)

    return scores, state


# ═══════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",  required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--action", default="squat",
                        choices=list(ACTION_MODEL_MAP.keys()),
                        help="动作类型，默认 squat")
    args = parser.parse_args()

    with open(args.input, "r", encoding="utf-8") as f:
        rep_sample = json.load(f)

    scores, state = infer_rep(rep_sample, action=args.action)

    print("Scores:", scores)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)

    print("State saved:", out_path)


if __name__ == "__main__":
    main()