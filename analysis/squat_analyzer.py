from analysis.base_analyzer import BaseActionAnalyzer
from analysis.analysis_types import ActionAnalysisResult, ActionFeedback

class SquatAnalyzer(BaseActionAnalyzer):
    def __init__(self):
        # 可调参数（评委很爱）
        self.KNEE_OK = 90
        self.KNEE_DANGER = 60
        self.SYMMETRY_THRESH = 15
        self.TORSO_MAX = 45

    def analyze(self, features):
        angles = features.joint_angles
        posture = features.posture

        feedback = []
        score = 100
        metrics = {}

        left_knee = angles.get("left_knee")
        right_knee = angles.get("right_knee")

        # 膝关节深度
        if left_knee and right_knee:
            avg_knee = (left_knee + right_knee) / 2
            metrics["knee_angle"] = avg_knee

            if avg_knee > self.KNEE_OK:
                feedback.append(ActionFeedback(
                    "warning", "下蹲深度不足"
                ))
                score -= 20

            if avg_knee < self.KNEE_DANGER:
                feedback.append(ActionFeedback(
                    "danger", "膝关节弯曲过度，注意受伤风险"
                ))
                score -= 30

            # 对称性
            diff = abs(left_knee - right_knee)
            metrics["knee_symmetry"] = diff

            if diff > self.SYMMETRY_THRESH:
                feedback.append(ActionFeedback(
                    "warning", "左右膝关节不对称，可能存在代偿"
                ))
                score -= 15

        # 躯干前倾
        torso_angle = posture.get("torso_angle")
        if torso_angle:
            metrics["torso_angle"] = torso_angle
            if torso_angle > self.TORSO_MAX:
                feedback.append(ActionFeedback(
                    "warning", "身体前倾过大，请收紧核心"
                ))
                score -= 15

        if score < 0:
            score = 0

        if not feedback:
            feedback.append(ActionFeedback(
                "ok", "动作标准，保持节奏"
            ))

        return ActionAnalysisResult(
            action="squat",
            score=score,
            feedback=feedback,
            metrics=metrics
        )
