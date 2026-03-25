# demo_squat.py

import cv2
import json
from pathlib import Path

from pose.pose_estimator import BlazePoseEstimator
from pose.pose_features import PoseFeatureExtractor
from fsm.squat_fsm import SquatFSM
from fsm.fsm_types import SquatState
from analysis.squat_analyzer import SquatAnalyzer

from train.infer import infer_rep

# ========== 初始化 ==========
Path("outputs").mkdir(exist_ok=True)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

pose_estimator    = BlazePoseEstimator()
feature_extractor = PoseFeatureExtractor()
squat_fsm         = SquatFSM()
squat_analyzer    = SquatAnalyzer()

font = cv2.FONT_HERSHEY_SIMPLEX

# ── GRU 推理需要的双缓冲 ──────────────────────────────────────────────
# kp_buffer  : 每帧存储 pose.to_xy_vector()，随视频流持续追加
# rep_kp_start: 当前 rep 进入 DESCENDING 时的帧索引
kp_buffer:    list[list[float]] = []
rep_kp_start: int = 0
# ─────────────────────────────────────────────────────────────────────

# 上一帧的 FSM 状态，用于检测 STANDING→DESCENDING 的边沿
prev_fsm_state = SquatState.STANDING

# 最近一次推理结果，用于持续显示在画面上
last_scores: dict | None = None
last_state:  dict | None = None


def draw_keypoints(frame, keypoints):
    h, w, _ = frame.shape
    for name, (x, y, z, v) in keypoints.landmarks.items():
        if v < 0.5:
            continue
        cv2.circle(frame, (int(x * w), int(y * h)), 5, (0, 255, 0), -1)


def draw_scores(frame, scores: dict):
    """在画面右上角显示推理分数。"""
    h, w, _ = frame.shape
    lines = [
        f"Score : {scores['total_score']:.1f}",
        f"Depth : {scores['depth']:.1f}",
        f"Sym   : {scores['symmetry']:.1f}",
        f"Stab  : {scores['stability']:.1f}",
        f"Tempo : {scores['tempo']:.1f}",
        f"Risk  : {scores['risk']:.2f}",
    ]
    for i, line in enumerate(lines):
        color = (0, 0, 255) if (i == 5 and scores["risk"] > 0.5) else (0, 255, 255)
        cv2.putText(frame, line, (w - 260, 40 + i * 30),
                    font, 0.65, color, 2)


# ========== 主循环 ==========
frame_idx = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    keypoints = pose_estimator.infer(frame)

    if keypoints is None:
        # 无检测结果：填零帧保持帧索引连续
        kp_buffer.append([0.0] * 66)
        frame_idx += 1
        cv2.imshow("CoachEye Squat Demo", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break
        continue

    # ── 1. 把原始 keypoints 存入缓冲（GRU 序列用）
    kp_buffer.append(keypoints.to_xy_vector())

    # ── 2. 提取角度特征，驱动 FSM
    features  = feature_extractor.extract(keypoints, frame.shape)
    fsm_out   = squat_fsm.update(features)
    cur_state = fsm_out.state

    # ── 3. 记录 rep 起始帧（STANDING → DESCENDING 的边沿）
    if prev_fsm_state == SquatState.STANDING and cur_state == SquatState.DESCENDING:
        rep_kp_start = frame_idx

    prev_fsm_state = cur_state

    # ── 4. 绘制关键点
    draw_keypoints(frame, keypoints)

    # ── 5. HUD：状态 + 计数
    cv2.putText(frame, f"State: {cur_state.name}",
                (30, 40), font, 0.8, (255, 255, 255), 2)
    cv2.putText(frame, f"Count: {fsm_out.count}",
                (30, 80), font, 0.8, (0, 255, 255), 2)

    # ── 6. 持续显示上一次推理分数
    if last_scores is not None:
        draw_scores(frame, last_scores)

    # ── 7. rep 完成：切片 → 构建 sequence → GRU 推理
    if fsm_out.rep_finished:
        print("\n====== New Rep ======")

        # 传统规则分析（保留原有逻辑）
        analysis = squat_analyzer.analyze(features)
        print("Rule score:", analysis.score)
        for fb in analysis.feedback:
            print(f"  [{fb.level}] {fb.message}")

        # 切出本 rep 的 keypoints 序列
        kp_slice = kp_buffer[rep_kp_start: frame_idx + 1]

        if len(kp_slice) >= 5:
            rep_sample = {
                "sequence": [
                    {"t": t, "keypoints": kp}
                    for t, kp in enumerate(kp_slice)
                ]
            }

            scores, state = infer_rep(rep_sample)
            last_scores   = scores
            last_state    = state

            rep_id = fsm_out.count

            # 保存 rep JSON（调试用，可按需关闭）
            rep_path = Path("outputs") / f"squat_rep_{rep_id:03d}.json"
            with open(rep_path, "w", encoding="utf-8") as f:
                json.dump(rep_sample, f, ensure_ascii=False)

            # 保存 state JSON（Agent 用）
            state_path = Path("outputs") / f"squat_state_{rep_id:03d}.json"
            with open(state_path, "w", encoding="utf-8") as f:
                json.dump(state, f, indent=2, ensure_ascii=False)

            print("GRU scores :", scores)
            print("Agent state:", json.dumps(state["rep_quality"], ensure_ascii=False))
        else:
            print(f"[warn] kp_slice too short ({len(kp_slice)} frames), skip GRU infer")

    frame_idx += 1

    cv2.imshow("CoachEye Squat Demo", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()