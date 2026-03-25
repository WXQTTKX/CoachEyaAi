# rep/rep_types.py
from dataclasses import dataclass, asdict
from typing import Optional


@dataclass
class RepMeta:
    rep_id: int
    start_ts: float
    end_ts: float
    duration: float

    def to_dict(self):
        return asdict(self)

@dataclass
class KinematicsFeature:
    knee_min: float
    knee_max: float
    knee_range: float

    hip_min: Optional[float]
    hip_range: Optional[float]

    com_min_y: Optional[float]
    com_range_y: Optional[float]

    def to_dict(self):
        return asdict(self)


@dataclass
class SymmetryFeature:
    knee_lr_diff_mean: float
    knee_lr_diff_max: float
    hip_lr_diff_mean: Optional[float]

    def to_dict(self):
        return asdict(self)

@dataclass
class StabilityFeature:
    torso_sway_std: Optional[float]
    com_sway_std: Optional[float]

    def to_dict(self):
        return asdict(self)

@dataclass
class TimingFeature:
    descend_time: float
    ascend_time: float
    descend_ascend_ratio: float

    def to_dict(self):
        return asdict(self)

@dataclass
class RepFeature:
    meta: RepMeta
    kinematics: KinematicsFeature
    symmetry: SymmetryFeature
    stability: StabilityFeature
    timing: TimingFeature

    def to_dict(self):
        return {
            "meta": self.meta.to_dict(),
            "kinematics": self.kinematics.to_dict(),
            "symmetry": self.symmetry.to_dict(),
            "stability": self.stability.to_dict(),
            "timing": self.timing.to_dict(),
        }