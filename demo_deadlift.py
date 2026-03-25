# demo/demo_deadlift.py

import cv2
import json
from pathlib import Path

from pose.pose_estimator import BlazePoseEstimator
from pose.pose_features import PoseFeatureExtractor
from fsm.deadlift_fsm import DeadliftFSM, DeadliftState

from train.infer import infer_rep

# ========== 初始化 ==========
Path("outputs").mkdir(exist_ok=True)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

pose_estimator    = BlazePoseEstimator()
feature_extractor = PoseFeatureExtractor()
deadlift_fsm      = DeadliftFSM()

font = cv2.FONT_HERSHEY_SIMPLEX

kp_buffer:    list[list[float]] = []
rep_kp_start: int = 0

prev_fsm_state = DeadliftState.STANDING
last_scores:  dict | None = None


def draw_keypoints(frame, keypoints):
    h, w, _ = frame.shape
    for name, (x, y, z, v) in keypoints.landmarks.items():
        if v < 0.5:
            continue
        cv2.circle(frame, (int(x * w), int(y * h)), 5, (0, 255, 0), -1)


def draw_scores(frame, scores: dict, support_leg: str):
    h, w, _ = frame.shape
    lines = [
        f"Score : {scores['total_score']:.1f}",
        f"Depth : {scores['depth']:.1f}",
        f"Sym   : {scores['symmetry']:.1f}",
        f"Stab  : {scores['stability']:.1f}",
        f"Tempo : {scores['tempo']:.1f}",
        f"Risk  : {scores['risk']:.2f}",
        f"Leg   : {support_leg}",
    ]
    for i, line in enumerate(lines):
        color = (0, 0, 255) if (i == 5 and scores["risk"] > 0.5) else (0, 255, 255)
        cv2.putText(frame, line, (w - 260, 40 + i * 30), font, 0.65, color, 2)


# ========== 主循环 ==========
frame_idx = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    keypoints = pose_estimator.infer(frame)

    if keypoints is None:
        kp_buffer.append([0.0] * 66)
        frame_idx += 1
        cv2.imshow("CoachEye Deadlift Demo", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break
        continue

    kp_buffer.append(keypoints.to_xy_vector())
    features  = feature_extractor.extract(keypoints, frame.shape)
    fsm_out   = deadlift_fsm.update(features)
    cur_state = fsm_out.state

    # 记录 rep 起始帧
    if (prev_fsm_state == DeadliftState.STANDING
            and cur_state == DeadliftState.DESCENDING):
        rep_kp_start = frame_idx

    prev_fsm_state = cur_state

    draw_keypoints(frame, keypoints)

    if fsm_out.support_leg == 'UNKNOWN':
        cv2.putText(frame, "Detecting support leg...",
                    (30, 40), font, 0.7, (200, 200, 0), 2)
    else:
        cv2.putText(frame, f"State: {cur_state.name}",
                    (30, 40), font, 0.8, (255, 255, 255), 2)
        cv2.putText(frame, f"Count: {fsm_out.count}",
                    (30, 80), font, 0.8, (0, 255, 255), 2)
        cv2.putText(frame, f"Leg  : {fsm_out.support_leg}",
                    (30, 120), font, 0.7, (200, 200, 200), 2)

    if last_scores is not None:
        draw_scores(frame, last_scores, fsm_out.support_leg or '')

    if fsm_out.rep_finished:
        print(f"\n====== New Rep (Deadlift) ======")
        print(f"Support leg: {fsm_out.support_leg}")

        kp_slice = kp_buffer[rep_kp_start: frame_idx + 1]

        if len(kp_slice) >= 5:
            rep_sample = {
                "sequence": [
                    {"t": t, "keypoints": kp}
                    for t, kp in enumerate(kp_slice)
                ],
                "meta": {"action": "deadlift"},
            }

            scores, state = infer_rep(rep_sample, action="deadlift")
            last_scores   = scores

            rep_id = fsm_out.count

            rep_path = Path("outputs") / f"deadlift_rep_{rep_id:03d}.json"
            with open(rep_path, "w", encoding="utf-8") as f:
                json.dump(rep_sample, f, ensure_ascii=False)

            state_path = Path("outputs") / f"deadlift_state_{rep_id:03d}.json"
            with open(state_path, "w", encoding="utf-8") as f:
                json.dump(state, f, indent=2, ensure_ascii=False)

            print("GRU scores :", scores)
            print("Agent state:", json.dumps(state["rep_quality"], ensure_ascii=False))
        else:
            print(f"[warn] kp_slice too short ({len(kp_slice)} frames), skip")

    frame_idx += 1

    cv2.imshow("CoachEye Deadlift Demo", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()