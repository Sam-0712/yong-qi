"""State abstraction over the minimal information set.

In the old five-tuple S = (qa, qp, la, lp, r) the "last move" is redundant:
  - get_valid_moves does not use last_move_idx
  - neither judge nor transition depends on history
So the game is a Markov game, and the true state is only (qa, qp, mode[, r]).

In addition:
  - zero-sum symmetry: swapping sides gives V(qp,qa) = -V(qa,qp); at (q,q), V = 0
  - the round r only matters for discounting / endgame truncation; a stationary
    solution may set r=None

This module is the target state representation of the B/C refactor; legacy code
still uses the 5-tuple (see core.rules).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Optional, Tuple

QI_MAX = 5
MODE_STANDARD = 0   # standard mode, no 无气拨
MODE_NO_QI = 1      # no-qi mode


@dataclass(frozen=True, slots=True)
class State:
    qa: int
    qp: int
    mode: int = MODE_STANDARD
    r: Optional[int] = None

    def key(self) -> Tuple[int, int, int, int]:
        return (self.qa, self.qp, self.mode, -1 if self.r is None else self.r)

    def is_symmetric(self) -> bool:
        return self.qa == self.qp

    def canon(self) -> Tuple["State", bool]:
        """Return (canonical state, whether a swap happened). Used to compress the value table via zero-sum symmetry."""
        if self.qa >= self.qp:
            return self, False
        return State(self.qp, self.qa, self.mode, self.r), True

    def to_legacy(self) -> Tuple[int, int, int, int, int]:
        """Convert to the legacy five-tuple (last move set to 0); only for interop with legacy modules."""
        return (self.qa, self.qp, 0, 0, 0 if self.r is None else self.r)


def iter_states(mode: int = MODE_STANDARD,
                horizon: Optional[int] = None,
                symmetric_only: bool = False) -> Iterator[State]:
    """Enumerate states.

    horizon=None: stationary solution, r is not part of the state (only qa, qp are enumerated).
    horizon=H   : finite horizon, enumerate r in [0, H).
    symmetric_only: enumerate only qa>=qp (exploit symmetry).
    """
    rounds = [None] if horizon is None else list(range(horizon))
    for qa in range(QI_MAX + 1):
        for qp in range(QI_MAX + 1):
            if symmetric_only and qa < qp:
                continue
            for r in rounds:
                yield State(qa, qp, mode, r)


def init_state(mode: int = MODE_STANDARD, qi: int = 3,
               r: Optional[int] = 0) -> State:
    return State(qi, qi, mode, r)
