# analysis/rep_feature_builder.py
import numpy as np

def rep_to_feature_vector(rep_frames):
    """
    rep_frames: List[PoseFeatures]
    return: np.ndarray (15,)
    """

    def avg(values):
        return float(np.mean(values)) if values else 0.0

    # ===== 膝关节（左右平均）=====
    left_knee = [f.joint_angles.get("left_knee", 0.0) for f in rep_frames]
    right_knee = [f.joint_angles.get("right_knee", 0.0) for f in rep_frames]
    knee = [(l + r) / 2 for l, r in zip(left_knee, right_knee)]

    # ===== 髋关节 =====
    left_hip = [f.joint_angles.get("left_hip", 0.0) for f in rep_frames]
    right_hip = [f.joint_angles.get("right_hip", 0.0) for f in rep_frames]
    hip = [(l + r) / 2 for l, r in zip(left_hip, right_hip)]

    # ===== 其它示例特征（你已有的继续）=====
    depth = [f.posture.get("depth", 0.0) for f in rep_frames]
    torso = [f.posture.get("torso_angle", 0.0) for f in rep_frames]

    feature_vec = np.array([
        avg(knee),
        min(knee),
        max(knee),

        avg(hip),
        min(hip),
        max(hip),

        avg(depth),
        min(depth),

        avg(torso),

        len(rep_frames),   # rep 时长 proxy
        np.std(knee),
        np.std(hip),
        np.std(depth),
        np.std(torso),

        1.0  # bias / 占位（保持 15 维）
    ], dtype=np.float32)

    return feature_vec
