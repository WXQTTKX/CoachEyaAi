# fsm/deadlift_fsm.py
"""
单侧负重单腿硬拉 FSM

与深蹲/保加利亚蹲的核心区别：
  - 主驱动信号：支撑腿髋角（躯干前倾→直立），而非膝角
    膝角在不同人之间差异太大（38~137°），不适合作为统一阈值
  - 支撑腿自动判断：与 BulgarianFSM 相同，取前 WARMUP_FRAMES 帧
    髋部 y 坐标均值，y 更大（位置更低）的一侧为支撑腿

FSM 状态转移：
    STANDING   髋角 > STAND_ANGLE
    DESCENDING 髋角下降中（躯干前倾）
    BOTTOM     髋角 < BOTTOM_ANGLE
    ASCENDING  髋角回升中（躯干直立）
    → STANDING 完成一次 rep
"""

from __future__ import annotations
from dataclasses import dataclass
from enum import Enum, auto


class DeadliftState(Enum):
    STANDING   = auto()
    DESCENDING = auto()
    BOTTOM     = auto()
    ASCENDING  = auto()


@dataclass
class DeadliftFSMOutput:
    state:        DeadliftState
    prev_state:   DeadliftState
    count:        int
    rep_finished: bool
    support_leg:  str           # 'LEFT' / 'RIGHT' / 'UNKNOWN'
    rep:          dict | None = None


class DeadliftFSM:
    """
    单腿硬拉有限状态机。

    需要 features.joint_angles 包含：
        'left_hip'  / 'right_hip'   （由 PoseFeatureExtractor 提供）
    需要 features.posture 包含：
        'left_hip_y' / 'right_hip_y' （由扩展后的 PoseFeatureExtractor 提供）
    """

    STAND_ANGLE   = 155   # 髋角站立判定（>155° 视为站直）
    BOTTOM_ANGLE  = 130   # 髋角底部判定（<130° 视为到达底部，覆盖浅硬拉）
    ANGLE_EPS     = 2     # 抗抖动（度）
    ABORT_GRACE   = 5     # 进入 DESCENDING 后前 N 帧不判断 abort
    WARMUP_FRAMES = 10    # 支撑腿判断所需帧数

    def __init__(self):
        self.state        = DeadliftState.STANDING
        self.count        = 0
        self.prev_hip     = None
        self.support_leg: str | None = None

        self._warmup_count     = 0
        self._left_hip_y_sum   = 0.0
        self._right_hip_y_sum  = 0.0
        self._frames_in_descending = 0

    # ------------------------------------------------------------------
    # 对外接口
    # ------------------------------------------------------------------

    def update(self, features) -> DeadliftFSMOutput:
        prev_state = self.state

        # warmup：判断支撑腿
        if self.support_leg is None:
            self._update_warmup(features)
            return DeadliftFSMOutput(
                state=self.state, prev_state=prev_state,
                count=self.count, rep_finished=False,
                support_leg='UNKNOWN', rep=None,
            )

        # 取支撑腿髋角
        angles = features.joint_angles
        hip = angles.get('left_hip' if self.support_leg == 'LEFT' else 'right_hip')

        if hip is None:
            return DeadliftFSMOutput(
                state=self.state, prev_state=prev_state,
                count=self.count, rep_finished=False,
                support_leg=self.support_leg, rep=None,
            )

        delta = (hip - self.prev_hip) if self.prev_hip is not None else 0.0
        self.prev_hip = hip

        rep_finished = False
        rep_data     = None

        # ── FSM 转移（髋角驱动）
        if self.state == DeadliftState.STANDING:
            if hip < self.STAND_ANGLE:
                self.state = DeadliftState.DESCENDING
                self._frames_in_descending = 0

        elif self.state == DeadliftState.DESCENDING:
            self._frames_in_descending += 1
            if hip < self.BOTTOM_ANGLE:
                self.state = DeadliftState.BOTTOM
            elif (self._frames_in_descending > self.ABORT_GRACE
                  and delta > self.ANGLE_EPS
                  and hip > self.STAND_ANGLE):
                # 髋角回升且已超过站立阈值：误触发，abort
                self.state = DeadliftState.STANDING

        elif self.state == DeadliftState.BOTTOM:
            # 髋角开始回升（delta > 0 表示角度增大 = 躯干直立）
            if delta > self.ANGLE_EPS:
                self.state = DeadliftState.ASCENDING

        elif self.state == DeadliftState.ASCENDING:
            if hip > self.STAND_ANGLE:
                self.state    = DeadliftState.STANDING
                self.count   += 1
                rep_finished  = True
                rep_data = {
                    "rep_id":      self.count - 1,
                    "support_leg": self.support_leg,
                }

        return DeadliftFSMOutput(
            state=self.state, prev_state=prev_state,
            count=self.count, rep_finished=rep_finished,
            support_leg=self.support_leg, rep=rep_data,
        )

    def reset(self):
        self.state     = DeadliftState.STANDING
        self.prev_hip  = None
        self._frames_in_descending = 0

    # ------------------------------------------------------------------
    # warmup
    # ------------------------------------------------------------------

    def _update_warmup(self, features):
        posture = features.posture
        lhy = posture.get('left_hip_y')
        rhy = posture.get('right_hip_y')

        if lhy is not None: self._left_hip_y_sum  += lhy
        if rhy is not None: self._right_hip_y_sum += rhy
        self._warmup_count += 1

        if self._warmup_count >= self.WARMUP_FRAMES:
            self.support_leg = (
                'LEFT' if self._left_hip_y_sum >= self._right_hip_y_sum else 'RIGHT'
            )