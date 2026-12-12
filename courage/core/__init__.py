"""Core: game rules and state abstraction."""

from .rules import (
    MOVES, MOVES_ATTR, MOVE_TO_IDX, IDX_TO_MOVE,
    HIT_JUMP, MAX_QI, CATEGORY_NAMES, MOVE_CATEGORY,
    judge, transition, get_valid_moves,
)
from .state import (
    State, QI_MAX, MODE_STANDARD, MODE_NO_QI,
    iter_states, init_state,
)

__all__ = [
    "MOVES", "MOVES_ATTR", "MOVE_TO_IDX", "IDX_TO_MOVE",
    "HIT_JUMP", "MAX_QI", "CATEGORY_NAMES", "MOVE_CATEGORY",
    "judge", "transition", "get_valid_moves",
    "State", "QI_MAX", "MODE_STANDARD", "MODE_NO_QI",
    "iter_states", "init_state",
]
