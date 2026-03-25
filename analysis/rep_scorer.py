from analysis.scoring_config import SCORING_CONFIG
from analysis.score_utils import linear_score, clamp


class RepScorer:
    def score(self, rep):
        scores = {}

        cfg = SCORING_CONFIG

        # ===== Depth =====
        scores["depth"] = linear_score(
            rep.kinematics.knee_min,
            cfg["depth"]["ideal_knee_min"],
            cfg["depth"]["max_knee_min"],
            reverse=True
        )

        # ===== Range =====
        scores["range"] = linear_score(
            rep.kinematics.knee_range,
            cfg["range"]["ideal_knee_range"],
            cfg["range"]["min_knee_range"],
            reverse=False
        )

        # ===== Symmetry =====
        scores["symmetry"] = linear_score(
            rep.symmetry.knee_lr_diff_mean,
            cfg["symmetry"]["ideal_lr_diff"],
            cfg["symmetry"]["max_lr_diff"],
            reverse=True
        )

        # ===== Stability =====
        scores["stability"] = linear_score(
            rep.stability.com_sway_std,
            cfg["stability"]["ideal_com_sway"],
            cfg["stability"]["max_com_sway"],
            reverse=True
        )

        # ===== Tempo =====
        ratio_error = abs(
            rep.timing.descend_ascend_ratio -
            cfg["tempo"]["ideal_descend"] / cfg["tempo"]["ideal_ascend"]
        )

        scores["tempo"] = linear_score(
            ratio_error,
            0.0,
            cfg["tempo"]["max_ratio_error"],
            reverse=True
        )

        # ===== 加权总分 =====
        total = 0.0
        for k, w in cfg["weights"].items():
            total += scores[k] * w

        return {
            "total_score": round(total * 100, 1),
            "breakdown": {k: round(v * 100, 1) for k, v in scores.items()}
        }
