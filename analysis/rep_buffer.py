# analysis/rep_buffer.py
class RepFeatureBuffer:
    """
    在一次 rep 内缓存 PoseFeatures
    """
    def __init__(self):
        self.frames = []

    def reset(self):
        self.frames.clear()

    def add(self, features):
        self.frames.append(features)

    def is_empty(self):
        return len(self.frames) == 0
