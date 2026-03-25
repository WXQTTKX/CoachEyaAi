# train/train_gru.py
"""
用法：
    python -m train.train_gru --data_dir   dataset/deadlift/deadlift_reps --save_path  models/deadlift_gru.pt --max_len    100 --min_frames 15 --epochs     80
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from train.feature_loader import load_rep_sequence_from_json
from train.normalizer import SequenceNormalizer
from train.temporal_gru import GRURepRegressor


# ═══════════════════════════════════════════════════════════════════════
# 常量
# ═══════════════════════════════════════════════════════════════════════

LABEL_KEYS = ["total_score", "depth", "symmetry", "stability", "tempo", "risk"]
INPUT_DIM  = 66
SEED       = 42


# ═══════════════════════════════════════════════════════════════════════
# 路径收集 + min_frames 过滤
# ═══════════════════════════════════════════════════════════════════════

def collect_paths(dirs: list[Path], min_frames: int = 15) -> list[Path]:
    all_paths, skipped = [], []
    for d in dirs:
        for p in sorted(d.glob("*.json")):
            try:
                with open(p, encoding="utf-8") as f:
                    meta = json.load(f).get("meta", {})
                frames = meta.get("frames", 9999)
                if frames < min_frames:
                    skipped.append((p.name, frames))
                else:
                    all_paths.append(p)
            except Exception as e:
                skipped.append((p.name, f"err:{e}"))

    print(f"[data] collected : {len(all_paths)} samples")
    if skipped:
        print(f"[data] filtered  : {len(skipped)} (frames < {min_frames})")
        for name, r in skipped:
            print(f"         skip {name}  ({r} frames)")
    return all_paths


# ═══════════════════════════════════════════════════════════════════════
# 分层划分（stratified by score bucket）
# ═══════════════════════════════════════════════════════════════════════

def stratified_split(
    paths: list[Path], val_ratio: float = 0.2
) -> tuple[list[Path], list[Path]]:
    """按 total_score 的 10 分档做分层 8:2 划分。"""

    def bucket(p: Path) -> int:
        with open(p, encoding="utf-8") as f:
            return int(json.load(f)["labels"]["total_score"] // 10 * 10)

    bucket_map: dict[int, list[Path]] = defaultdict(list)
    for p in paths:
        bucket_map[bucket(p)].append(p)

    train_paths, val_paths = [], []
    for b, ps in bucket_map.items():
        random.shuffle(ps)
        cut = max(1, int(len(ps) * (1 - val_ratio)))
        train_paths.extend(ps[:cut])
        val_paths.extend(ps[cut:])

    random.shuffle(train_paths)
    random.shuffle(val_paths)
    return train_paths, val_paths


# ═══════════════════════════════════════════════════════════════════════
# 过采样：将训练集按分数档扩充到目标数量
# ═══════════════════════════════════════════════════════════════════════

def oversample(paths: list[Path], target_per_bucket: int = 30) -> list[Path]:
    """
    按 total_score 的 10 分档分组，对样本数不足 target_per_bucket 的档
    做有放回随机复制，使各档数量均≥ target_per_bucket。

    目的：缓解 90 分样本（~90条）对低分样本（50分仅~5条）的数量压制。

    target_per_bucket=30 的含义：
      - 50分档：5条 → 复制到 30条（×6）
      - 70分档：14条 → 复制到 30条（×2）
      - 80分档：53条 → 不复制（已超过30）
      - 90分档：118条 → 不复制（已超过30）
    """

    def bucket(p: Path) -> int:
        with open(p, encoding="utf-8") as f:
            return int(json.load(f)["labels"]["total_score"] // 10 * 10)

    bucket_map: dict[int, list[Path]] = defaultdict(list)
    for p in paths:
        bucket_map[bucket(p)].append(p)

    result = []
    for b, ps in bucket_map.items():
        if len(ps) < target_per_bucket:
            # 有放回采样补足
            extra = random.choices(ps, k=target_per_bucket - len(ps))
            result.extend(ps + extra)
            print(f"[oversample] bucket={b}: {len(ps)} → {len(ps)+len(extra)}")
        else:
            result.extend(ps)

    random.shuffle(result)
    print(f"[oversample] total after oversampling: {len(result)}")
    return result


# ═══════════════════════════════════════════════════════════════════════
# Dataset
# ═══════════════════════════════════════════════════════════════════════

class RepSequenceDataset(Dataset):

    def __init__(
        self,
        json_paths:  list[Path],
        max_len:     int = 100,
        normalizer:  SequenceNormalizer | None = None,
    ):
        self.max_len    = max_len
        self.normalizer = normalizer
        self.samples: list[tuple[torch.Tensor, torch.Tensor]] = []

        for path in json_paths:
            try:
                seq, label_dict = load_rep_sequence_from_json(str(path))
            except Exception as e:
                print(f"[skip] {path.name}: {e}")
                continue
            if label_dict is None:
                continue
            self.samples.append((self._align(seq), self._parse_label(label_dict)))

        scores = [s[1][0].item() for s in self.samples]
        dist   = Counter(int(s) for s in scores)
        print(f"[dataset] {len(self.samples)} samples  "
              f"score dist: { {k: dist[k] for k in sorted(dist)} }")

    def _align(self, seq: torch.Tensor) -> torch.Tensor:
        T, D = seq.shape
        if T == self.max_len:
            return seq
        if T > self.max_len:
            return seq[torch.linspace(0, T - 1, self.max_len).long()]
        return torch.cat([seq, torch.zeros(self.max_len - T, D)], dim=0)

    def _parse_label(self, d: dict) -> torch.Tensor:
        return torch.tensor([float(d[k]) for k in LABEL_KEYS], dtype=torch.float32)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        seq, label = self.samples[idx]
        if self.normalizer is not None:
            seq = self.normalizer.transform(seq)
        return seq, label


# ═══════════════════════════════════════════════════════════════════════
# 加权损失（指数权重，低分惩罚更重）
# ═══════════════════════════════════════════════════════════════════════

class WeightedRepLoss(nn.Module):
    """
    样本权重：w = exp((100 - score) / 30)  温度=30，比之前(20)更平缓
      score=90 → w ≈ 1.4x
      score=80 → w ≈ 1.9x
      score=70 → w ≈ 2.7x
      score=50 → w ≈ 5.3x

    与 target_per_bucket=20 的过采样配合，在数量和梯度两个维度放大低分
    样本影响，但幅度比之前(温度20+bucket30)温和，避免过度压制90分段。
    """

    def __init__(self, score_weight: float = 1.0, risk_weight: float = 10.0):
        super().__init__()
        self.score_weight = score_weight
        self.risk_weight  = risk_weight

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # 指数样本权重
        sample_w = torch.exp((100.0 - target[:, 0]) / 30.0).to(pred.device)  # (B,)

        # 加权 MSE（前5维：分数）
        diff_sq    = (pred[:, :5] - target[:, :5]) ** 2
        loss_score = (diff_sq.mean(dim=1) * sample_w).mean()

        # 加权 BCE（第6维：risk）
        pr = pred[:, 5].clamp(1e-7, 1 - 1e-7)
        tr = target[:, 5].clamp(0.0, 1.0)
        bce       = -(tr * torch.log(pr) + (1 - tr) * torch.log(1 - pr))
        loss_risk = (bce * sample_w).mean()

        return self.score_weight * loss_score + self.risk_weight * loss_risk


# ═══════════════════════════════════════════════════════════════════════
# 训练
# ═══════════════════════════════════════════════════════════════════════

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train(args):
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train] device      : {device}")
    print(f"[train] max_len     : {args.max_len}")
    print(f"[train] min_frames  : {args.min_frames}")
    print(f"[train] oversample  : target_per_bucket={args.target_per_bucket}")

    # ── 收集路径
    dirs = [Path(args.data_dir)]
    if args.data_dir2:
        dirs.append(Path(args.data_dir2))
    all_paths = collect_paths(dirs, min_frames=args.min_frames)
    if not all_paths:
        raise RuntimeError("No valid samples found.")

    # ── 分层划分
    train_paths, val_paths = stratified_split(all_paths, val_ratio=0.2)
    print(f"[train] split       : train={len(train_paths)}  val={len(val_paths)}")

    # ── 过采样（仅对训练集）
    train_paths = oversample(train_paths, target_per_bucket=args.target_per_bucket)

    # ── Fit normalizer（用过采样后的训练集，但重复路径只读一次）
    print("[train] fitting normalizer ...")
    unique_train = list(set(train_paths))
    raw_seqs = []
    for p in unique_train:
        try:
            seq, _ = load_rep_sequence_from_json(str(p))
            raw_seqs.append(seq)
        except Exception:
            pass
    normalizer = SequenceNormalizer().fit(raw_seqs)

    # ── Dataset / DataLoader
    train_ds = RepSequenceDataset(train_paths, max_len=args.max_len, normalizer=normalizer)
    val_ds   = RepSequenceDataset(val_paths,   max_len=args.max_len, normalizer=normalizer)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size,
        shuffle=True, drop_last=False, num_workers=0,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size,
        shuffle=False, drop_last=False, num_workers=0,
    )

    # ── 模型
    model = GRURepRegressor(
        input_dim=INPUT_DIM,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
    ).to(device)
    print(f"[train] model params: {sum(p.numel() for p in model.parameters()):,}")

    # ── 优化器 + 调度器
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.01
    )
    criterion = WeightedRepLoss(score_weight=1.0, risk_weight=10.0)

    # ── 训练循环
    best_val_loss = float("inf")
    no_improve    = 0
    save_path     = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"\n{'Epoch':>6} {'train':>10} {'val':>10} {'lr':>10}  note")
    print("-" * 52)

    for epoch in range(1, args.epochs + 1):

        model.train()
        train_loss = 0.0
        for seq_b, lbl_b in train_loader:
            seq_b, lbl_b = seq_b.to(device), lbl_b.to(device)
            optimizer.zero_grad()
            loss = criterion(model(seq_b), lbl_b)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            train_loss += loss.item() * len(seq_b)
        train_loss /= len(train_ds)
        scheduler.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for seq_b, lbl_b in val_loader:
                seq_b, lbl_b = seq_b.to(device), lbl_b.to(device)
                val_loss += criterion(model(seq_b), lbl_b).item() * len(seq_b)
        val_loss /= max(len(val_ds), 1)

        lr_now = scheduler.get_last_lr()[0]
        note   = ""

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            no_improve    = 0
            note          = "✓ saved"
            torch.save(
                {
                    "model":      model.state_dict(),
                    "input_dim":  INPUT_DIM,
                    "hidden_dim": args.hidden_dim,
                    "num_layers": args.num_layers,
                    "max_len":    args.max_len,
                    "mean":       normalizer.mean,
                    "std":        normalizer.std,
                },
                save_path,
            )
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"[train] early stop at epoch {epoch} "
                      f"(no improve {args.patience} epochs)")
                break

        print(f"{epoch:6d} {train_loss:10.4f} {val_loss:10.4f} {lr_now:10.2e}  {note}")

    print(f"\n[train] done.  best val loss = {best_val_loss:.4f}")
    print(f"[train] model saved → {save_path}")


# ═══════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir",          required=True)
    parser.add_argument("--data_dir2",         default=None)
    parser.add_argument("--save_path",         default="models/rep_gru.pt")
    parser.add_argument("--max_len",           type=int,   default=100)
    parser.add_argument("--min_frames",        type=int,   default=15)
    parser.add_argument("--target_per_bucket", type=int,   default=20,
                        help="过采样目标：每个10分档至少有多少训练样本")
    parser.add_argument("--epochs",            type=int,   default=80)
    parser.add_argument("--batch_size",        type=int,   default=16)
    parser.add_argument("--hidden_dim",        type=int,   default=128)
    parser.add_argument("--num_layers",        type=int,   default=2)
    parser.add_argument("--dropout",           type=float, default=0.3)
    parser.add_argument("--lr",                type=float, default=1e-3)
    parser.add_argument("--patience",          type=int,   default=20)
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()