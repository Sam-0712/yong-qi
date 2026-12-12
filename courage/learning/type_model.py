"""Opponent type posterior: update likelihoods over a set of "scripted types" instead of fixed constant ghost weights.

Why this is needed (measured):
- In R1 most scripts play 防御; only R2 branches (4-move script 吐气 / 2-move script 馒头).
- The decision happens before R2, so first-order frequency / short sequences alone cannot tell them apart; a fixed
  robust ghost can only seesaw between "4-move 80% / 2-move 16%" and "4-move 20% / 2-move 74%".
- The correct approach is to maintain a type posterior: P(type | observed sequence), then mix μ over types.

All type policies are defined by rules/scripts and contain no hand-tuned probabilities; the posterior is updated with
Bayesian likelihoods, and an impossible observed action is only down-weighted, never zeroed (which keeps adaptability
to non-stationary opponents).
"""

from __future__ import annotations

from typing import Dict, List, Optional

from ..bots.opponents import EXPLOIT4 as _EXPLOIT4
from ..bots.opponents import OPPONENTS, TYPE_SET
from ..core.rules import get_valid_moves
from ..bots.opponents import converter_policy  # noqa: F401  (kept exported for legacy scripts)

EXPLOIT4 = list(_EXPLOIT4)          # legacy name compatibility; defined in bots/opponents.py
DEFAULT_TYPES = list(TYPE_SET)      # type set keeps a single source together with the style library


def _uniform(legal: List[str]) -> Dict[str, float]:
    u = 1.0 / len(legal) if legal else 0.0
    return {m: u for m in legal}


def _norm(d: Dict[str, float], legal: List[str]) -> Dict[str, float]:
    p = {m: max(float(d.get(m, 0.0)), 0.0) for m in legal}
    s = sum(p.values())
    if s <= 1e-12:
        return _uniform(legal)
    return {m: v / s for m, v in p.items()}


class OpponentTypeModel:
    """Type posterior + per-type mixture μ. Interface aligned with BeliefTracker.opp_weights."""

    def __init__(self, mode: int = 0, types: Optional[List[str]] = None,
                 prior: Optional[Dict[str, float]] = None,
                 decay: float = 1.0, eps: float = 0.02,
                 smooth: float = 0.02, max_steps: int = 24):
        self.mode = mode
        self.types = list(types or DEFAULT_TYPES)
        self.decay = min(1.0, max(0.0, decay))
        self.eps = max(1e-6, eps)
        self.smooth = min(1.0, max(0.0, smooth))
        self.max_steps = max_steps
        p = prior or {}
        w = {t: max(0.0, float(p.get(t, 1.0))) for t in self.types}
        if sum(w.values()) <= 1e-12:
            w = {t: 1.0 for t in self.types}
        s = sum(w.values())
        self.prior = {t: w[t] / s for t in self.types}
        self.reset()

    def reset(self) -> None:
        self.w = dict(self.prior)
        self.steps = 0
        self.last_own: Optional[str] = None

    # ── type policies ──
    def _policy(self, t: str, qa: int, qp: int,
                last_own: Optional[str]) -> Dict[str, float]:
        """Script distribution of type t (**opponent's view**: qp is the opponent's own qi).

        All scripts come from ``courage/bots/opponents.py`` -- the "hypothetical opponent" of the type posterior and
        the "actually running opponent" of evaluation must be the same object, otherwise the hit rate / win rate
        measures something else.
        """
        legalB = get_valid_moves(qp, mode=self.mode)
        if not legalB:
            return {}
        spec = OPPONENTS.get(t)
        if spec is None:
            return _uniform(legalB)
        return spec.policy(qp, qa, t=self.steps, own_last=None,
                           opp_last=last_own, mode=self.mode)

    # ── observation update ──
    def observe(self, qa: int, qp: int, own_move: str, opp_move: str) -> None:
        lik = {}
        for t in self.types:
            p = self._policy(t, qa, qp, self.last_own)
            lik[t] = p.get(opp_move, 0.0)
        w = {}
        for t in self.types:
            w[t] = (self.w[t] ** self.decay) * (self.eps + lik[t])
        s = sum(w.values())
        if s <= 1e-12:
            w = dict(self.prior)
        else:
            w = {t: v / s for t, v in w.items()}
        if self.smooth > 0:
            w = {t: (1.0 - self.smooth) * w[t] + self.smooth * self.prior[t]
                 for t in self.types}
        self.w = w
        self.steps = min(self.steps + 1, self.max_steps)
        self.last_own = own_move

    # ── current μ ──
    def opp_weights(self, qa: int, qp: int, legal: List[str],
                    last_own: Optional[str] = None) -> Dict[str, float]:
        if not legal:
            return {}
        lo = self.last_own if last_own is None else last_own
        w = {m: 0.0 for m in legal}
        for t, wt in self.w.items():
            if wt <= 0:
                continue
            p = self._policy(t, qa, qp, lo)
            for m, pv in p.items():
                if m in w:
                    w[m] += wt * pv
        w = _norm(w, legal)
        if self.smooth > 0:
            u = _uniform(legal)
            w = {m: (1.0 - self.smooth) * w[m] + self.smooth * u[m] for m in legal}
        return w

    def top_types(self, k: int = 3) -> List[tuple[str, float]]:
        return sorted(self.w.items(), key=lambda kv: -kv[1])[:k]
