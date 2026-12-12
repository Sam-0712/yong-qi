"""Exact value oracle: fold "the phases the opponent genuinely depends on" into the state before taking the best response.

Why this module is needed
-------------------------
``best_response.solve_best_response`` solves BR over the 36 ``(qa,qp)`` states, assuming the
opponent policy is a function of **current qi only**. But real patterns often depend on phase:

    alternate_low   depends on the opponent's own previous move (吐气→馒头→吐气…)
    mirror/anti_jump depend on our previous move
    4-hand/2-hand   depends on the round count

For these opponents, the "36-state marginal BR" is equivalent to assuming the opponent
re-draws independently every round, which **systematically underestimates** the attainable
value (the opponent's periodic structure is free value). Evaluation is precisely about
quantifying that gap.

Approach: splice the phase ``needs`` that the opponent policy genuinely reads into the state,
yielding an augmented MDP of size ``36 × 10^k`` (k<=2) or ``36 × (t_max+1)`` — a few hundred
cells at most, still exact value iteration at millisecond speed. Transitions/judging do not
depend on history (see ``core/state.py``), so augmentation only affects "the opponent's move
distribution" and does not break the MDP structure: whenever the opponent moves, the phase
advances deterministically by one step.

Output
------
``solve_aug`` returns ``V`` (an upper bound on the value achievable against **any** opponent)
and ``Q``. Comparing it pointwise with the Q the agent actually used gives "per-decision
regret" — more precise than 80-game win rates, zero noise, and it pins down exactly which
cell got the value wrong.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..core.rules import IDX_TO_MOVE, MOVE_TO_IDX, MOVES, get_valid_moves, judge, next_qi
from ..core.state import MODE_STANDARD, QI_MAX

DEFAULT_GAMMA = 0.95
DEFAULT_T_MAX = 4          # at t >= 4 both the 4-hand and 2-hand patterns have reached steady state

LAST_MAX = len(MOVES) + 1  # 0=None, 1..9=MOVES
_LAST_ALIASES = {"own_last": "bl", "opp_last": "al"}


def normalize_needs(needs: Sequence[str]) -> Tuple[str, ...]:
    """Translate the styles' phase names into this module's dimension names (own_last→bl, opp_last→al)."""
    out: List[str] = []
    for n in needs:
        k = _LAST_ALIASES.get(n, n)
        if k not in ("al", "bl", "t"):
            raise ValueError(f"unknown phase: {n}")
        if k not in out:
            out.append(k)
    return tuple(out)


@dataclass
class AugTables:
    """Augmented MDP tensors. State tuples are fixed as (qa, qp, al, bl, t)."""

    mode: int
    needs: Tuple[str, ...]
    t_max: int
    states: List[Tuple[int, int, int, int, int]]
    movesA: List[List[str]]
    movesB: List[List[str]]
    term: np.ndarray        # (S,A,B) bool
    pay: np.ndarray         # (S,A,B) terminal payoff (AI perspective)
    succ: np.ndarray        # (S,A,B) successor state index
    maskA: np.ndarray       # (S,A)
    maskB: np.ndarray       # (S,B)
    _idx: np.ndarray        # projection index table (6,6,LAST_MAX,LAST_MAX,t_max+1)

    def index(self, qa: int, qp: int, al: int = 0, bl: int = 0, t: int = 0) -> int:
        if "al" not in self.needs:
            al = 0
        if "bl" not in self.needs:
            bl = 0
        if "t" not in self.needs:
            t = 0
        else:
            t = min(int(t), self.t_max)
        si = int(self._idx[qa, qp, al, bl, t])
        if si < 0:
            raise KeyError(f"state not in the augmented space: {(qa, qp, al, bl, t)}")
        return si


def build_aug(mode: int = MODE_STANDARD, needs: Sequence[str] = (),
              t_max: int = DEFAULT_T_MAX) -> AugTables:
    """Build the augmented MDP from needs. With needs=() it is isomorphic to ``equilibrium.build_tables``."""
    needs = normalize_needs(needs)
    t_dim = (t_max + 1) if "t" in needs else 1
    al_vals = range(LAST_MAX) if "al" in needs else range(1)
    bl_vals = range(LAST_MAX) if "bl" in needs else range(1)
    t_vals = range(t_dim)

    qs = range(QI_MAX + 1)
    amax = max(len(get_valid_moves(q, mode=mode)) for q in qs)
    bmax = amax

    states: List[Tuple[int, int, int, int, int]] = []
    idx = np.full((QI_MAX + 1, QI_MAX + 1, LAST_MAX, LAST_MAX, t_dim), -1,
                  dtype=np.int64)
    for qa in qs:
        for qp in qs:
            for al in al_vals:
                for bl in bl_vals:
                    for t in t_vals:
                        idx[qa, qp, al, bl, t] = len(states)
                        states.append((qa, qp, al, bl, t))

    S = len(states)
    term = np.zeros((S, amax, bmax), dtype=bool)
    pay = np.zeros((S, amax, bmax), dtype=np.float64)
    succ = np.zeros((S, amax, bmax), dtype=np.int64)
    maskA = np.zeros((S, amax), dtype=np.float64)
    maskB = np.zeros((S, bmax), dtype=np.float64)
    movesA: List[List[str]] = []
    movesB: List[List[str]] = []

    for si, (qa, qp, al, bl, t) in enumerate(states):
        va = get_valid_moves(qa, mode=mode)
        vb = get_valid_moves(qp, mode=mode)
        movesA.append(va)
        movesB.append(vb)
        maskA[si, :len(va)] = 1.0
        maskB[si, :len(vb)] = 1.0
        for i, a in enumerate(va):
            nqa = next_qi(qa, a)
            nal = MOVE_TO_IDX[a] if "al" in needs else 0
            for j, b in enumerate(vb):
                w = judge(a, b)
                if w != 0:
                    term[si, i, j] = True
                    pay[si, i, j] = float(w)
                    continue
                nbl = MOVE_TO_IDX[b] if "bl" in needs else 0
                nt = min(t + 1, t_max) if "t" in needs else 0
                succ[si, i, j] = idx[nqa, next_qi(qp, b), nal, nbl, nt]

    return AugTables(mode, needs, t_max if "t" in needs else 0, states,
                     movesA, movesB, term, pay, succ, maskA, maskB, idx)


def opp_matrix(T: AugTables,
               opp_fn: Callable[..., Dict[str, float]]) -> np.ndarray:
    """Compress the opponent policy into an (S,B) matrix.

    ``opp_fn(own, opp, t, own_last, opp_last)`` uses the **opponent's own** perspective
    (own = opponent's qi), with the same signature as
    ``courage.bots.opponents.OpponentSpec.policy``.
    """
    S, B = T.maskB.shape
    Y = np.zeros((S, B), dtype=np.float64)
    for si, (qa, qp, al, bl, t) in enumerate(T.states):
        vb = T.movesB[si]
        own_last = IDX_TO_MOVE.get(bl)
        opp_last = IDX_TO_MOVE.get(al)
        dist = opp_fn(qp, qa, t, own_last, opp_last) or {}
        for j, b in enumerate(vb):
            Y[si, j] = max(float(dist.get(b, 0.0)), 0.0)
        s = Y[si].sum()
        if s <= 1e-12:                       # no support → uniform (consistent with the BR implementation)
            Y[si, :len(vb)] = 1.0 / len(vb)
        else:
            Y[si] /= s
    return Y


@dataclass
class AugSolution:
    tables: AugTables
    V: np.ndarray
    Y: np.ndarray
    gamma: float
    sweeps: int

    # ── value lookups ──
    def value(self, qa: int, qp: int, al: int = 0, bl: int = 0, t: int = 0) -> float:
        return float(self.V[self.tables.index(qa, qp, al, bl, t)])

    def q_row(self, qa: int, qp: int, al: int = 0, bl: int = 0,
              t: int = 0) -> np.ndarray:
        """Exact Q of each of our actions in this state (aligned with ``tables.movesA[si]``)."""
        si = self.tables.index(qa, qp, al, bl, t)
        return self.q_row_at(si)

    def q_row_at(self, si: int) -> np.ndarray:
        T = self.tables
        M = np.where(T.term[si], T.pay[si],
                     self.gamma * self.V[T.succ[si]])
        return M @ self.Y[si]

    def q_matrix(self) -> np.ndarray:
        """Q of all states, (S,A)."""
        T = self.tables
        M = np.where(T.term, T.pay, self.gamma * self.V[T.succ])
        return np.einsum("sab,sb->sa", M, self.Y)

    def policy(self) -> List[Dict[str, float]]:
        """Optimal response policy (one distribution per state, split evenly on ties)."""
        Q = self.q_matrix()
        out: List[Dict[str, float]] = []
        for si, va in enumerate(self.tables.movesA):
            n = len(va)
            q = np.where(self.tables.maskA[si, :n] > 0, Q[si, :n], -np.inf)
            best = q.max()
            idx = [i for i in range(n) if q[i] >= best - 1e-9]
            out.append({va[i]: 1.0 / len(idx) for i in idx})
        return out


def solve_aug(T: AugTables, opp_fn: Callable[..., Dict[str, float]],
              gamma: float = DEFAULT_GAMMA, max_sweeps: int = 4000,
              tol: float = 1e-10, Y: Optional[np.ndarray] = None) -> AugSolution:
    """Exact best response over the augmented states (one-sided MDP value iteration, no shaping terms)."""
    Y = opp_matrix(T, opp_fn) if Y is None else Y
    S = len(T.states)
    V = np.zeros(S)
    sweeps = 0
    for sw in range(1, max_sweeps + 1):
        sweeps = sw
        cont = gamma * V[T.succ]
        M = np.where(T.term, T.pay, cont)
        Q = np.einsum("sab,sb->sa", M, Y)
        Qm = np.where(T.maskA > 0, Q, -1e9)
        Vn = Qm.max(1)
        d = float(np.abs(Vn - V).max())
        V = Vn
        if d < tol:
            break
    return AugSolution(T, V, Y, gamma, sweeps)


def solve_style(name: str, mode: int = MODE_STANDARD, gamma: float = DEFAULT_GAMMA,
                t_max: int = DEFAULT_T_MAX) -> AugSolution:
    """Convenience entry point: solve the exact value directly for a ``courage.bots.opponents`` style."""
    from ..bots.opponents import OPPONENTS
    spec = OPPONENTS[name]
    T = build_aug(mode, spec.needs, t_max)
    return solve_aug(T, spec.policy, gamma=gamma)


def oracle_for(spec, mode: int = MODE_STANDARD, gamma: float = DEFAULT_GAMMA,
               t_max: int = DEFAULT_T_MAX) -> AugSolution:
    T = build_aug(mode, spec.needs, t_max)
    return solve_aug(T, spec.policy, gamma=gamma)
