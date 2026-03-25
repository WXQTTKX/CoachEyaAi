# 在项目根目录: python dataset/check_bulgarian_infer.py
import torch, json, sys, random
from pathlib import Path
sys.path.insert(0, '.')
from train.infer import infer_rep

paths = list(Path('dataset/bulgarian/bulgarian_reps').glob('*.json'))
random.shuffle(paths)

print(f"{'file':<30} {'true':>6} {'pred':>6} {'err':>6}")
print('-' * 55)
for p in paths[:10]:
    d = json.load(open(p))
    true_score = d['labels']['total_score']
    scores, _ = infer_rep(d)
    pred_score = scores['total_score']
    print(f"{p.name:<30} {true_score:>6.1f} {pred_score:>6.1f} {abs(pred_score-true_score):>6.1f}")