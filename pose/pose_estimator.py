# pose/pose_estimator.py
import cv2
import os
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from .pose_types import PoseKeypoints


class BlazePoseEstimator:
    """
    BlazePose / PoseLandmarker 封装
    对外统一使用 infer(frame) -> PoseKeypoints | None
    """

    def __init__(self, model_path: str | None = None):
        # === 自动定位项目根目录 ===
        if model_path is None:
            this_dir = os.path.dirname(os.path.abspath(__file__))
            project_root = os.path.abspath(os.path.join(this_dir, ".."))
            model_path = os.path.join(
                project_root,
                "models",
                "pose_landmarker_lite.task"
            )

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"PoseLandmarker model not found: {model_path}"
            )

        # === MediaPipe 初始化 ===
        base_options = python.BaseOptions(
            model_asset_path=model_path
        )

        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1
        )

        self.detector = vision.PoseLandmarker.create_from_options(options)
        self.frame_id = 0

        print(f"[PoseEstimator] Loaded model: {model_path}")

    def infer(self, frame_bgr):
        return self._estimate(frame_bgr)

    def _estimate(self, frame_bgr):
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=frame_rgb
        )

        result = self.detector.detect_for_video(
            mp_image, self.frame_id
        )
        self.frame_id += 1

        if not result.pose_landmarks:
            return None

        landmarks = result.pose_landmarks[0]
        return PoseKeypoints.from_mediapipe_landmarks(landmarks)
