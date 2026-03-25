# pose/pose_types.py
from dataclasses import dataclass
from typing import Dict, List, Tuple

# MediaPipe 全部 33 个 landmark index → 名称
MP_LANDMARK_NAMES = {
    0:  "NOSE",
    1:  "LEFT_EYE_INNER",
    2:  "LEFT_EYE",
    3:  "LEFT_EYE_OUTER",
    4:  "RIGHT_EYE_INNER",
    5:  "RIGHT_EYE",
    6:  "RIGHT_EYE_OUTER",
    7:  "LEFT_EAR",
    8:  "RIGHT_EAR",
    9:  "MOUTH_LEFT",
    10: "MOUTH_RIGHT",
    11: "LEFT_SHOULDER",
    12: "RIGHT_SHOULDER",
    13: "LEFT_ELBOW",
    14: "RIGHT_ELBOW",
    15: "LEFT_WRIST",
    16: "RIGHT_WRIST",
    17: "LEFT_PINKY",
    18: "RIGHT_PINKY",
    19: "LEFT_INDEX",
    20: "RIGHT_INDEX",
    21: "LEFT_THUMB",
    22: "RIGHT_THUMB",
    23: "LEFT_HIP",
    24: "RIGHT_HIP",
    25: "LEFT_KNEE",
    26: "RIGHT_KNEE",
    27: "LEFT_ANKLE",
    28: "RIGHT_ANKLE",
    29: "LEFT_HEEL",
    30: "RIGHT_HEEL",
    31: "LEFT_FOOT_INDEX",
    32: "RIGHT_FOOT_INDEX",
}

# 按 index 顺序排列的名称列表，用于 to_xy_vector() 输出顺序
MP_LANDMARK_ORDER: List[str] = [MP_LANDMARK_NAMES[i] for i in range(33)]


@dataclass
class PoseKeypoints:
    """
    统一的人体关键点数据结构
    所有坐标均为 0~1 的归一化坐标（MediaPipe 原生）
    landmarks: name -> (x, y, z, visibility)
    """
    landmarks: Dict[str, Tuple[float, float, float, float]]

    @classmethod
    def from_mediapipe_landmarks(cls, mp_landmarks):
        """
        将 MediaPipe PoseLandmarker 输出转换为 PoseKeypoints（全33点）
        """
        data = {}
        for idx, name in MP_LANDMARK_NAMES.items():
            lm = mp_landmarks[idx]
            data[name] = (
                lm.x,
                lm.y,
                lm.z,
                lm.visibility if hasattr(lm, "visibility") else 1.0,
            )
        return cls(landmarks=data)

    def to_xy_vector(self) -> List[float]:
        """
        按 index 0→32 的顺序展平 (x, y)，返回长度 66 的列表。
        供 GRU sequence 的每帧特征使用。
        缺失点填 0.0。
        """
        vec = []
        for name in MP_LANDMARK_ORDER:
            if name in self.landmarks:
                x, y, _, _ = self.landmarks[name]
            else:
                x, y = 0.0, 0.0
            vec.extend([x, y])
        return vec  # len == 66


@dataclass
class PoseFeatures:
    joint_angles: Dict[str, float]
    posture: Dict[str, float]