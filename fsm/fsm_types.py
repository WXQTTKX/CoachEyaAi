from enum import Enum
from dataclasses import dataclass

class SquatState(Enum):
    STANDING = 0
    DESCENDING = 1
    BOTTOM = 2
    ASCENDING = 3

@dataclass
class FSMOutput:
    state: SquatState
    count: int
    rep_finished: bool
    prev_state: SquatState | None = None
    debug: dict = None
    rep: dict | None = None
