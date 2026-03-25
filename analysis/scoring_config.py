SCORING_CONFIG = {

    "depth": {
        "ideal_knee_min": 90,
        "max_knee_min": 120,
    },

    "range": {
        "ideal_knee_range": 90,
        "min_knee_range": 60,
    },

    "symmetry": {
        "ideal_lr_diff": 5,
        "max_lr_diff": 15,
    },

    "stability": {
        "ideal_com_sway": 5,
        "max_com_sway": 20,
    },

    "tempo": {
        "ideal_descend": 1.5,
        "ideal_ascend": 1.0,
        "max_ratio_error": 1.0,
    },

    "weights": {
        "depth": 0.25,
        "range": 0.20,
        "symmetry": 0.15,
        "stability": 0.20,
        "tempo": 0.20,
    }
}
