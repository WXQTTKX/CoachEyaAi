# train/feature_loader.py

import json
import numpy as np
import torch


def _flatten_keypoints(keypoints):
    """
    支持两种格式:

    [x1,y1,z1,x2,y2,z2,...]
    或
    [[x,y,z],[x,y,z],...]

    return:
        (D,)
    """

    kp = np.array(keypoints, dtype=np.float32)

    if kp.ndim == 2:
        kp = kp.reshape(-1)

    return kp


def load_rep_sequence_from_json(json_path: str):
    """
    读取 rep_sample.json

    return
    -------
    seq_tensor : (T, D)
    label_dict : dict or None
    """

    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)

    seq = []

    for frame in data["sequence"]:

        keypoints = frame.get("keypoints", None)

        if keypoints is None:
            continue

        kp = _flatten_keypoints(keypoints)

        seq.append(kp)

    if len(seq) == 0:
        raise ValueError("No valid keypoints in sequence")

    seq = np.stack(seq)

    seq_tensor = torch.tensor(seq, dtype=torch.float32)

    label = data.get("labels", None)

    return seq_tensor, label


def load_rep_sequence_from_dict(rep_sample: dict):
    """
    从内存 dict 读取 sequence

    return
    -------
    seq_tensor : (T, D)
    """

    seq = []

    for frame in rep_sample["sequence"]:

        keypoints = frame.get("keypoints", None)

        if keypoints is None:
            continue

        kp = _flatten_keypoints(keypoints)

        seq.append(kp)

    if len(seq) == 0:
        raise ValueError("No valid keypoints")

    seq = np.stack(seq)

    return torch.tensor(seq, dtype=torch.float32)