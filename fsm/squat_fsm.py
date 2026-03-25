import time
from fsm.base_fsm import BaseFSM
from fsm.fsm_types import SquatState, FSMOutput
from rep.rep_collector import RepCollector
from analysis.rep_scorer import RepScorer
class SquatFSM(BaseFSM):
    def __init__(self):
        self.state = SquatState.STANDING
        self.prev_knee = None
        self.count = 0
        self.collector = RepCollector()
        self.rep_id = 0

        # 可调参数
        self.STAND_ANGLE = 160
        self.BOTTOM_ANGLE = 90
        self.ANGLE_EPS = 2  # 抗抖动

    def update(self, features):
        ts = time.time()

        angles = features.joint_angles
        left = angles.get("left_knee")
        right = angles.get("right_knee")

        prev_state = self.state
        rep_finished = False
        rep_data = None

        if left is None or right is None:
            return FSMOutput(self.state, self.count, False, prev_state)

        knee = (left + right) / 2

        if self.prev_knee is None:
            self.prev_knee = knee
            return FSMOutput(self.state, self.count, False, prev_state)

        delta = knee - self.prev_knee

        # ---------- FSM ----------
        if self.state == SquatState.STANDING:
            if knee < self.STAND_ANGLE:
                self.state = SquatState.DESCENDING
                self.collector.on_start(ts)

        elif self.state == SquatState.DESCENDING:
            self.collector.on_frame(features, ts)
            if knee < self.BOTTOM_ANGLE:
                self.state = SquatState.BOTTOM
                self.collector.on_bottom(ts)
            elif delta > self.ANGLE_EPS:
                self.state = SquatState.STANDING
                self.collector.reset()

        elif self.state == SquatState.BOTTOM:
            self.collector.on_frame(features, ts)
            if delta > self.ANGLE_EPS:
                self.state = SquatState.ASCENDING

        elif self.state == SquatState.ASCENDING:
            self.collector.on_frame(features, ts)
            if knee > self.STAND_ANGLE:
                self.state = SquatState.STANDING
                self.count += 1
                rep_finished = True

                rep = self.collector.on_end(ts, self.rep_id)
                self.rep_id += 1
                self.collector.reset()

                if rep:
                    scorer = RepScorer()
                    score = scorer.score(rep)
                    rep_data = {
                        "rep_id": self.rep_id - 1,
                        "features": rep.to_dict(),
                        "score": score
                    }

        self.prev_knee = knee

        return FSMOutput(
            state=self.state,
            count=self.count,
            rep_finished=rep_finished,
            prev_state=prev_state,
            rep=rep_data
        )
