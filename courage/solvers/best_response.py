"""Best response to a given opponent policy (one-sided MDP value iteration, maximising payoff ≈ win rate).

Unlike equilibrium: here the opponent is treated as part of the environment (its action
distribution is fixed), so the AI only has to pick, for each state, the action that
maximises Q. In phase C the opponent model feeds opp_policy.

    Q(s,a) = Σ_b π_opp(b|s)·[ J(a,b) if terminal, else γ·V(s') ]
    V(s)   = max_a Q(s,a)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple

import numpy as np

from ..core.rules import next_qi
from ..core.state import MODE_STANDARD
from .equilibrium import Tables, build_tables


@dataclass
class BRResult:
    mode: int
    gamma: float
    policy: Dict[Tuple[int, int], Dict[str, float]]
    values: Dict[Tuple[int, int], float]
    meta: Dict[str, float] = field(default_factory=dict)
    # Per-state action values, so tools/trace.py can unfold the decision process
    q: Dict[Tuple[int, int], Dict[str, float]] = field(default_factory=dict)


def _opp_matrix(T: Tables, opp_policy: Dict[Tuple[int, int], Dict[str, float]]
                ) -> np.ndarray:
    S, B = T.maskB.shape
    Y = np.zeros((S, B), dtype=np.float64)
    for si, (qa, qp) in enumerate(T.states):
        pol = opp_policy.get((qa, qp), {})
        vb = T.movesB[si]
        for j, b in enumerate(vb):
            Y[si, j] = max(float(pol.get(b, 0.0)), 0.0)
        s = Y[si].sum()
        if s <= 1e-12:
            Y[si, :len(vb)] = 1.0 / len(vb)
        else:
            Y[si] /= s
    return Y


def solve_best_response(mode: int,
                        opp_policy: Dict[Tuple[int, int], Dict[str, float]],
                        gamma: float = 0.95, max_sweeps: int = 2000,
                        tol: float = 1e-7, step_cost: float = 0.0,
                        tables: Tables | None = None,
                        zero_penalty: float = 0.0) -> BRResult:
    """One-sided best response (exact value iteration over 36 states).

    step_cost     : subtract c per round; penalises endless draws and rewards
                    actively breaking the game open.
    zero_penalty  : states entered after knocking our qi to 0 have their continuation
                    value scored as V-w.

    Historically this function also had four parameters: qi_floor/floor_win (a qi-reserve
    constraint), temp (softmax over Q), death_penalty (risk aversion) and kappa (min-mixing
    over the μ support). Measured results showed none of them were ever wired into the
    production path (PlayerConfig has no such fields at all); the one exception is the
    problem kappa was meant to solve — "a one-sided μ cannot express that the opponent will
    target me" — which is now handled by the channel-disagreement pricing in
    ``br_channels.py``, at the right granularity (namely "I can't tell which opponent I am
    facing").
    """
    T = tables if tables is not None else build_tables(mode)
    S = len(T.states)
    Y = _opp_matrix(T, opp_policy)
    allow = T.maskA > 0
    pay = T.pay

    # "Zeroed-out" penalty: states entered after knocking our qi to 0 have their value
    # scored as V-w.
    # Why: at 0 qi there are no attacking moves, so we can only climb back if the opponent
    # blunders. And a one-sided μ cannot express "the opponent will target me" (if I play
    # 防御 it switches to a guard-breaking move), so V(0,·) is systematically
    # overestimated (measured +0.69, whereas coming back from 0 qi is almost 0 in real
    # games). This term claws back that overestimate; it only affects the **continuation**
    # branch, not "I win outright this round".
    if zero_penalty > 0:
        zero_mask = np.zeros((S, T.maskA.shape[1]), dtype=np.float64)
        for si, (qa, _qp) in enumerate(T.states):
            for i, a in enumerate(T.movesA[si]):
                if next_qi(qa, a) == 0:
                    zero_mask[si, i] = 1.0
    else:
        zero_mask = None

    V = np.zeros(S)
    Q = np.zeros((S, T.maskA.shape[1]))
    sweeps = 0
    for sw in range(1, max_sweeps + 1):
        sweeps = sw
        cont = gamma * V[T.succ] - step_cost
        if zero_mask is not None:
            cont = cont - zero_penalty * zero_mask[:, :, None]
        M = np.where(T.term, pay, cont)
        Q = np.einsum("sab,sb->sa", M, Y)
        Qm = np.where(allow, Q, -1e9)
        Vn = Qm.max(1)
        d = float(np.abs(Vn - V).max())
        V = Vn
        if d < tol:
            break

    policy: Dict[Tuple[int, int], Dict[str, float]] = {}
    qtab: Dict[Tuple[int, int], Dict[str, float]] = {}
    for si, (qa, qp) in enumerate(T.states):
        va = T.movesA[si]
        n = len(va)
        q = np.where(allow[si, :n], Q[si, :n], -1e9)
        qtab[(qa, qp)] = {va[i]: float(q[i]) for i in range(n)}
        best = q.max()
        idx = [i for i in range(n) if q[i] >= best - 1e-9]
        policy[(qa, qp)] = {va[i]: 1.0 / len(idx) for i in idx}
    values = {(qa, qp): float(V[si]) for si, (qa, qp) in enumerate(T.states)}
    return BRResult(mode, gamma, policy, values, {"sweeps": sweeps}, qtab)
