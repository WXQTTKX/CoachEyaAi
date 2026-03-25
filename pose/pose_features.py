# pose/pose_features.py
import numpy as np
from .pose_types import PoseFeatures
from .utils import calculate_angle, EMAFilter


class PoseFeatureExtractor:
    def __init__(self):
        # filter 的 key 必须和 joint_angles 的 key 完全一致
        self.filters = {
            "left_knee":   EMAFilter(),
            "right_knee":  EMAFilter(),
            "left_elbow":  EMAFilter(),
            "right_elbow": EMAFilter(),
            "hip_angle":   EMAFilter(),
            "com_y":       EMAFilter(),
            # 单侧髋部 y 坐标，供 BulgarianFSM / DeadliftFSM 支撑腿判断使用
            "left_hip_y":  EMAFilter(),
            "right_hip_y": EMAFilter(),
            # 双侧髋角，供 DeadliftFSM 驱动 FSM 使用
            "left_hip":    EMAFilter(),
            "right_hip":   EMAFilter(),
        }

    def extract(self, keypoints, image_shape) -> PoseFeatures:
        h, w = image_shape[:2]
        lm = keypoints.landmarks

        def p(name):
            """返回像素坐标 + 可见度"""
            if name not in lm:
                return None, 0.0
            x, y, _, v = lm[name]
            return np.array([x * w, y * h]), v

        joint_angles = {}
        posture = {}

        # ================== 膝关节 ==================
        # 左膝
        hip, v1 = p("LEFT_HIP")
        knee, v2 = p("LEFT_KNEE")
        ankle, v3 = p("LEFT_ANKLE")

        if hip is not None and min(v1, v2, v3) > 0.5:
            angle = calculate_angle(hip, knee, ankle)
            joint_angles["left_knee"] = self.filters["left_knee"].update(angle)

        # 右膝
        hip, v1 = p("RIGHT_HIP")
        knee, v2 = p("RIGHT_KNEE")
        ankle, v3 = p("RIGHT_ANKLE")

        if hip is not None and min(v1, v2, v3) > 0.5:
            angle = calculate_angle(hip, knee, ankle)
            joint_angles["right_knee"] = self.filters["right_knee"].update(angle)

        # ================== 肘关节（非 FSM 核心） ==================
        # 左肘
        shoulder, v1 = p("LEFT_SHOULDER")
        elbow, v2 = p("LEFT_ELBOW")
        wrist, v3 = p("LEFT_WRIST")

        if shoulder is not None and min(v1, v2, v3) > 0.5:
            angle = calculate_angle(shoulder, elbow, wrist)
            joint_angles["left_elbow"] = self.filters["left_elbow"].update(angle)

        # 右肘
        shoulder, v1 = p("RIGHT_SHOULDER")
        elbow, v2 = p("RIGHT_ELBOW")
        wrist, v3 = p("RIGHT_WRIST")

        if shoulder is not None and min(v1, v2, v3) > 0.5:
            angle = calculate_angle(shoulder, elbow, wrist)
            joint_angles["right_elbow"] = self.filters["right_elbow"].update(angle)

        # ================== 髋角（DeadliftFSM 核心，双侧都算）==================
        # 左髋：左肩→左髋→左膝
        shoulder, v1 = p("LEFT_SHOULDER")
        hip, v2      = p("LEFT_HIP")
        knee, v3     = p("LEFT_KNEE")

        if shoulder is not None and min(v1, v2, v3) > 0.5:
            hip_angle = calculate_angle(shoulder, hip, knee)
            joint_angles["left_hip"] = self.filters["left_hip"].update(hip_angle)
            # 保留 posture["hip_angle"] 兼容现有深蹲/保加利亚蹲 FSM
            posture["hip_angle"] = joint_angles["left_hip"]

        # 右髋：右肩→右髋→右膝
        shoulder, v1 = p("RIGHT_SHOULDER")
        hip, v2      = p("RIGHT_HIP")
        knee, v3     = p("RIGHT_KNEE")

        if shoulder is not None and min(v1, v2, v3) > 0.5:
            hip_angle = calculate_angle(shoulder, hip, knee)
            joint_angles["right_hip"] = self.filters["right_hip"].update(hip_angle)

        # ================== 重心 COM ==================
        com_points = []
        for name in ["LEFT_SHOULDER", "RIGHT_SHOULDER", "LEFT_HIP", "RIGHT_HIP"]:
            pt, v = p(name)
            if pt is not None and v > 0.5:
                com_points.append(pt)

        if len(com_points) >= 3:
            com_points = np.array(com_points)
            com_y = np.mean(com_points[:, 1]) / h
            posture["com_y"] = self.filters["com_y"].update(com_y)

        # ================== 单侧髋部 Y（BulgarianFSM 支撑腿判断） ==================
        # 使用归一化坐标（除以 h），与 extract_bulgarian.py 的计算方式一致
        lhip, v_lh = p("LEFT_HIP")
        if lhip is not None and v_lh > 0.5:
            posture["left_hip_y"] = self.filters["left_hip_y"].update(lhip[1] / h)

        rhip, v_rh = p("RIGHT_HIP")
        if rhip is not None and v_rh > 0.5:
            posture["right_hip_y"] = self.filters["right_hip_y"].update(rhip[1] / h)

        return PoseFeatures(
            joint_angles=joint_angles,
            posture=posture
        )