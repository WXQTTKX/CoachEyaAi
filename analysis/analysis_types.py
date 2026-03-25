from dataclasses import dataclass
from typing import List, Dict

@dataclass
class ActionFeedback:
    level: str              # "ok" | "warning" | "danger"
    message: str

@dataclass
class ActionAnalysisResult:
    action: str
    score: float            # 0 ~ 100
    feedback: List[ActionFeedback]
    metrics: Dict[str, float]
