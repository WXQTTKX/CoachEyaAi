# rep/rep_collector.py
import time
import numpy as np
from statistics import mean
from rep.rep_types import (
    RepFeature, RepMeta,
    KinematicsFeature, SymmetryFeature,
    StabilityFeature, TimingFeature
)


class RepCollector:
    def __init__(self):
        self.reset()

    def reset(self):
        self.frames = []
        self.start_ts = None
        self.bottom_ts = None

    # ===== FSM 钩子 =====
    def on_start(self, ts: float):
        self.reset()
        self.start_ts = ts

    def on_bottom(self, ts: float):
        self.bottom_ts = ts

    def on_frame(self, features, ts: float):
        angles = features.joint_angles
        posture = features.posture

        frame = {
            "ts": ts,

            "left_knee": angles.get("left_knee"),
            "right_knee": angles.get("right_knee"),

            "left_hip": angles.get("left_hip"),
            "right_hip": angles.get("right_hip"),

            "com_y": posture.get("com_y"),
            "torso_x": posture.get("torso_x"),
        }

        self.frames.append(frame)

    def on_end(self, ts: float, rep_id: int) -> RepFeature | None:
        if self.start_ts is None or self.bottom_ts is None:
            return None
        return self._build_rep(ts, rep_id)

    # ===== 特征构建 =====
    def _build_rep(self, end_ts: float, rep_id: int) -> RepFeature:
        frames = self.frames

        # -------- 膝角 --------
        knees = [
            (f["left_knee"] + f["right_knee"]) / 2
            for f in frames
            if f["left_knee"] is not None and f["right_knee"] is not None
        ]

        knee_min = min(knees)
        knee_max = max(knees)

        # -------- 对称性 --------
        lr_diff = [
            abs(f["left_knee"] - f["right_knee"])
            for f in frames
            if f["left_knee"] is not None and f["right_knee"] is not None
        ]

        # -------- 重心 --------
        com_ys = [f["com_y"] for f in frames if f["com_y"] is not None]

        # -------- 节奏 --------
        descend_time = self.bottom_ts - self.start_ts
        ascend_time = end_ts - self.bottom_ts

        return RepFeature(
            meta=RepMeta(
                rep_id=rep_id,
                start_ts=self.start_ts,
                end_ts=end_ts,
                duration=end_ts - self.start_ts
            ),

            kinematics=KinematicsFeature(
                knee_min=knee_min,
                knee_max=knee_max,
                knee_range=knee_max - knee_min,

                hip_min=None,
                hip_range=None,

                com_min_y=min(com_ys) if com_ys else None,
                com_range_y=(max(com_ys) - min(com_ys)) if com_ys else None
            ),

            symmetry=SymmetryFeature(
                knee_lr_diff_mean=mean(lr_diff),
                knee_lr_diff_max=max(lr_diff),
                hip_lr_diff_mean=None
            ),

            stability=StabilityFeature(
                torso_sway_std=np.std(
                    [f["torso_x"] for f in frames if f["torso_x"] is not None]
                ) if any(f["torso_x"] is not None for f in frames) else None,
                com_sway_std=np.std(com_ys) if com_ys else None
            ),

            timing=TimingFeature(
                descend_time=descend_time,
                ascend_time=ascend_time,
                descend_ascend_ratio=descend_time / max(ascend_time, 1e-3)
            )
        )
