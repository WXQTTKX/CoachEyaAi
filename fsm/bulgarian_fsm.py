# fsm/bulgarian_fsm.py
"""
保加利亚蹲 FSM

与深蹲FSM的核心区别：
1. 单腿支撑：只追踪支撑腿（前腿）的膝角
2. 支撑腿自动判断：取视频前N帧髋部y坐标均值，y更大（位置更低）的一侧为支撑腿
3. 阈值不同：
   STAND_ANGLE = 150°（保加利亚蹲站立位比深蹲低，后腿抬高导致骨盆前倾）
   BOTTOM_ANGLE = 90° （覆盖底部33~90°范围的保守上界）
"""

from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum, auto


class BulgarianState(Enum):
    STANDING   = auto()
    DESCENDING = auto()
    BOTTOM     = auto()
    ASCENDING  = auto()


@dataclass
class BulgarianFSMOutput:
    state:        BulgarianState
    prev_state:   BulgarianState
    count:        int
    rep_finished: bool
    support_leg:  str               # 'LEFT' or 'RIGHT'
    rep:          dict | None = None


class BulgarianFSM:
    """
    保加利亚蹲有限状态机。

    支撑腿判断逻辑：
        前 WARMUP_FRAMES 帧内，持续统计双侧髋部 y 坐标均值。
        y 更大（画面中位置更低）的一侧为支撑腿（前腿脚踩地，髋部更低）。
        WARMUP_FRAMES 帧后支撑腿锁定，不再变更。
    """

    STAND_ANGLE  = 150   # 站立判定阈值（比深蹲155°低，骨盆前倾）
    BOTTOM_ANGLE = 90    # 底部判定阈值（覆盖样本底部33~90°）
    ANGLE_EPS    = 2     # 抗抖动
    ABORT_GRACE  = 5     # 进入DESCENDING后前N帧不判断abort
    WARMUP_FRAMES = 10   # 支撑腿判断所需帧数

    def __init__(self):
        self.state       = BulgarianState.STANDING
        self.count       = 0
        self.prev_knee   = None
        self.support_leg: str | None = None   # 'LEFT' or 'RIGHT'，warmup后锁定

        # warmup期间的髋部y累计
        self._warmup_count  = 0
        self._left_hip_y_sum  = 0.0
        self._right_hip_y_sum = 0.0

        self._frames_in_descending = 0

    # ------------------------------------------------------------------
    # 对外接口
    # ------------------------------------------------------------------

    def update(self, features) -> BulgarianFSMOutput:
        """
        features : PoseFeatures
            joint_angles 需包含 'left_knee' / 'right_knee'
            posture      需包含 'left_hip_y' / 'right_hip_y'（由特征提取器填入）
        """
        prev_state = self.state

        # ── 1. warmup：判断支撑腿
        if self.support_leg is None:
            self._update_warmup(features)
            return BulgarianFSMOutput(
                state=self.state, prev_state=prev_state,
                count=self.count, rep_finished=False,
                support_leg='UNKNOWN', rep=None,
            )

        # ── 2. 取支撑腿膝角
        angles = features.joint_angles
        if self.support_leg == 'LEFT':
            knee = angles.get('left_knee')
        else:
            knee = angles.get('right_knee')

        if knee is None:
            return BulgarianFSMOutput(
                state=self.state, prev_state=prev_state,
                count=self.count, rep_finished=False,
                support_leg=self.support_leg, rep=None,
            )

        delta = (knee - self.prev_knee) if self.prev_knee is not None else 0.0
        self.prev_knee = knee

        # ── 3. FSM 转移
        rep_finished = False
        rep_data     = None

        if self.state == BulgarianState.STANDING:
            if knee < self.STAND_ANGLE:
                self.state = BulgarianState.DESCENDING
                self._frames_in_descending = 0

        elif self.state == BulgarianState.DESCENDING:
            self._frames_in_descending += 1
            if knee < self.BOTTOM_ANGLE:
                self.state = BulgarianState.BOTTOM
            elif (self._frames_in_descending > self.ABORT_GRACE
                  and delta > self.ANGLE_EPS
                  and knee > self.STAND_ANGLE):
                self.state = BulgarianState.STANDING

        elif self.state == BulgarianState.BOTTOM:
            if delta > self.ANGLE_EPS:
                self.state = BulgarianState.ASCENDING

        elif self.state == BulgarianState.ASCENDING:
            if knee > self.STAND_ANGLE:
                self.state    = BulgarianState.STANDING
                self.count   += 1
                rep_finished  = True
                rep_data = {
                    "rep_id":      self.count - 1,
                    "support_leg": self.support_leg,
                }

        return BulgarianFSMOutput(
            state=self.state, prev_state=prev_state,
            count=self.count, rep_finished=rep_finished,
            support_leg=self.support_leg, rep=rep_data,
        )

    def reset(self):
        """重置FSM但保留支撑腿判断结果（同一视频内腿不换）。"""
        self.state     = BulgarianState.STANDING
        self.prev_knee = None
        self._frames_in_descending = 0

    # ------------------------------------------------------------------
    # 内部：warmup 支撑腿判断
    # ------------------------------------------------------------------

    def _update_warmup(self, features):
        posture = features.posture
        lhy = posture.get('left_hip_y')
        rhy = posture.get('right_hip_y')

        if lhy is not None:
            self._left_hip_y_sum  += lhy
        if rhy is not None:
            self._right_hip_y_sum += rhy

        self._warmup_count += 1

        if self._warmup_count >= self.WARMUP_FRAMES:
            # y 更大 = 画面中位置更低 = 脚踩地的支撑腿
            if self._left_hip_y_sum >= self._right_hip_y_sum:
                self.support_leg = 'LEFT'
            else:
                self.support_leg = 'RIGHT'