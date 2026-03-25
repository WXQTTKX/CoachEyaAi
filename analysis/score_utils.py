def clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


def linear_score(value, ideal, max_bad, reverse=False):
    """
    reverse=True 表示越小越好（如晃动）
    """
    if value is None:
        return 0.5  # 不确定，给中立分

    if reverse:
        if value <= ideal:
            return 1.0
        if value >= max_bad:
            return 0.0
        return 1.0 - (value - ideal) / (max_bad - ideal)

    else:
        if value >= ideal:
            return 1.0
        if value <= max_bad:
            return 0.0
        return (value - max_bad) / (ideal - max_bad)
