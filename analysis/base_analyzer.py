from abc import ABC, abstractmethod
from analysis.analysis_types import ActionAnalysisResult
from pose.pose_types import PoseFeatures

class BaseActionAnalyzer(ABC):
    @abstractmethod
    def analyze(self, features: PoseFeatures) -> ActionAnalysisResult:
        pass
