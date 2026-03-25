from abc import ABC, abstractmethod

class BaseFSM(ABC):
    @abstractmethod
    def update(self, features):
        pass
