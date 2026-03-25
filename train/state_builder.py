# train/state_builder.py

def build_state(scores):
    """
    scores 可以是 dict 或 list

    expected order:
    [
        total_score,
        depth,
        symmetry,
        stability,
        tempo,
        risk
    ]
    """

    if isinstance(scores, dict):

        total = scores["total_score"]
        depth = scores["depth"]
        symmetry = scores["symmetry"]
        stability = scores["stability"]
        tempo = scores["tempo"]
        risk = scores["risk"]

    else:
        # list / tensor
        total, depth, symmetry, stability, tempo, risk = scores

    state = {

        "rep_quality": {
            "total_score": round(float(total), 1),
            "depth": round(float(depth), 1),
            "symmetry": round(float(symmetry), 1),
            "stability": round(float(stability), 1),
            "tempo": round(float(tempo), 1),
            "risk": round(float(risk), 2),
        },

        # Agent-friendly flags
        "flags": {

            "depth_enough": depth > 60,
            "symmetry_good": symmetry > 60,
            "stable": stability > 60,

            # tempo太慢或太快
            "tempo_ok": 40 < tempo < 80,

            # injury risk
            "high_risk": risk > 0.5
        },

        "meta": {
            "source": "pose_gru_regressor",
            "confidence": 0.9
        }
    }

    return state