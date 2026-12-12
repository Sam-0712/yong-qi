"""Multi-channel risk BR: price "I can't tell which opponent I'm facing" into the Q values.

Why not solve it with a fixed prior
----------------------------------
The previous version used ``mixture_model``'s ``null_weight`` (the prior "I may understand
nothing") as a fallback. Measured, it turned out to be a seesaw: ``random`` wants it high
while ``strong``/the style zoo want it low; sweeping all of ``null ∈ [0.3,0.6]`` and
``eta ∈ [1,8]`` only slides the trade-off, with nobody winning everywhere — because a game
gives only 7~9 observations, so the prior's weight cannot be pushed down.

The right lever is not "how much prior to give" but **how large the disagreement between
channels is**:

    Q(a) = (1-κ)·Σ_c w_c·Q_c(a)  +  κ·min_{c: w_c>ε} Q_c(a)

- When the channels **agree**, min does nothing ⇒ zero premium on the style set (taking
  back that 0.05 per game);
- When the channels **disagree**, min kicks in ⇒ it degrades towards maximin, exactly the
  cure for ``random``-style "a few confident wrong answers" — be conservative where there
  is no information, where the cost is smallest.

This also connects back to the comment in ``best_response.py`` about "why kappa had to
exist": kappa was originally meant to price "the opponent will target me"; now it has a
more precise vehicle — **I can't tell which opponent I'm facing**.

Linear identity (guarantees bit-for-bit agreement with the old implementation at κ=0)
--------------------------------------
For a mixture p = Σ_c w_c·p_c we have
    Q_p(a) = Σ_c w_c·(Σ_b p_c(b)·M(a,b)) = Σ_c w_c·Q_c(a)
so the channel BR with κ=0 is **exactly equivalent** to "mix the distributions first, then
take BR"; it merely computes K sets of Q in exchange for a quantifiable disagreement.

Measured conclusion: this mechanism **brought no gain**; default κ=0 (kept for experiments)
--------------------------------------------------------
(1,1) endgame, 40 games per opponent, κ swept from 0 to 0.4:

    κ      strong  random  defensive  exploit4  converter  alternate_low  style zoo
    0.0    0.086   0.450   0.789      0.072      0.050      0.098          0.720
    0.2    0.086   0.526   0.743      0.050      0.050      0.098          0.714
    0.4    0.086   0.540   0.743      0.050      0.050      0.098          0.721

The total barely moves (2.265 → 2.270); it trades between `random` (worse) and
`defensive`/`exploit4` (better). Stronger disproof comes from the **correlation between
disagreement and loss**:

    r(disagreement, this-step regret): strong −0.37  random −0.01  defensive −0.17
                                       exploit4 −0.29  converter −0.67  alternate_low −0.99

The premise "large disagreement ⇒ large loss" has the **opposite sign** for 6 of the 7
opponents. The reason is obvious in ``tools/trace.py``: where we are genuinely wrong, the
channels are wrong **together** (they all stem from the same 12 scripts and the same
corpus), so the disagreement is actually small; whereas large disagreement tends to sit in
cells where several moves have similar value and any choice is roughly as good.

Corollary: **this is "shared bias", not "epistemic uncertainty"**. The Bayes-correct thing
is to mix by posterior probability (κ=0); min-mixing only holds when "the opponent picks
who it is in order to attack my uncertainty", which this game does not do. What should
change next is the **weighting basis of the channels** (use decision quality rather than
predictive likelihood), not adding more risk coefficients.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..core.rules import next_qi
from .best_response import _opp_matrix
from .equilibrium import Tables, build_tables

Policy = Dict[Tuple[int, int], Dict[str, float]]


@dataclass
class ChannelBRResult:
    mode: int
    gamma: float
    kappa: float
    weights: Dict[str, float]
    policy: Policy                              # actually used (after κ adjustment)
    values: Dict[Tuple[int, int], float]
    q_risk: Policy                              # (1-κ)·mean + κ·worst
    q_mean: Policy                              # purely risk-neutral
    q_lo: Policy                                # worst channel
    q_channels: Dict[str, Policy] = field(default_factory=dict)
    meta: Dict[str, float] = field(default_factory=dict)

    # ── derived quantities for tracing ──
    def spread(self, qa: int, qp: int) -> Dict[str, float]:
        """Per-action "mean − worst" gap = channel disagreement, ∈ [0,2] (Q ranges over [-1,1])."""
        m, lo = self.q_mean.get((qa, qp), {}), self.q_lo.get((qa, qp), {})
        return {a: float(m[a] - lo.get(a, m[a])) for a in m}

    def flip(self, qa: int, qp: int) -> bool:
        """Did κ change the argmax (= how far this decision "disagreed enough to flip")."""
        m, r = self.q_mean.get((qa, qp), {}), self.q_risk.get((qa, qp), {})
        if not m or not r:
            return False
        return _argmax(m) != _argmax(r)


def _argmax(d: Dict[str, float]) -> str:
    return max(d, key=lambda k: d[k])


def solve_channel_br(
        mode: int,
        policies: Dict[str, Policy],
        weights: Optional[Dict[str, float]] = None,
        kappa: float = 0.0,
        gamma: float = 0.95,
        max_sweeps: int = 2000,
        tol: float = 1e-7,
        step_cost: float = 0.0,
        zero_penalty: float = 0.0,
        tables: Optional[Tables] = None,
) -> ChannelBRResult:
    """Risk-adjusted best response over "a set of opponent-model channels".

    ``policies`` : {channel name: opponent distributions over the 36 states}
    ``weights``  : channel weights (None = uniform)
    ``kappa``    : 0 = risk-neutral (equivalent to the old BR); 1 = pure maximin over channels
    """
    if not policies:
        raise ValueError("at least one channel is required")
    T = tables if tables is not None else build_tables(mode)
    S = len(T.states)
    names = list(policies)

    if weights is None:
        w = {c: 1.0 / len(names) for c in names}
    else:
        s = sum(max(0.0, weights.get(c, 0.0)) for c in names)
        w = ({c: max(0.0, weights.get(c, 0.0)) / s for c in names} if s > 1e-12
             else {c: 1.0 / len(names) for c in names})
    active = [c for c in names if w[c] > 1e-6] or names

    Ys = {c: _opp_matrix(T, policies[c]) for c in names}
    Ymean = sum(w[c] * Ys[c] for c in names)
    allow = T.maskA > 0

    pay = T.pay
    if zero_penalty > 0:
        zero_mask = np.zeros((S, T.maskA.shape[1]), dtype=np.float64)
        for si, (qa, _qp) in enumerate(T.states):
            for i, a in enumerate(T.movesA[si]):
                if next_qi(qa, a) == 0:
                    zero_mask[si, i] = 1.0
    else:
        zero_mask = None

    kappa = min(1.0, max(0.0, float(kappa)))
    V = np.zeros(S)
    Qmean = np.zeros((S, T.maskA.shape[1]))
    Qlo = np.zeros_like(Qmean)
    Qs: Dict[str, np.ndarray] = {c: np.zeros_like(Qmean) for c in names}
    sweeps = 0
    for sw in range(1, max_sweeps + 1):
        sweeps = sw
        cont = gamma * V[T.succ] - step_cost
        if zero_mask is not None:
            cont = cont - zero_penalty * zero_mask[:, :, None]
        M = np.where(T.term, pay, cont)
        Qs = {c: np.einsum("sab,sb->sa", M, Ys[c]) for c in names}
        Qmean = sum(w[c] * Qs[c] for c in names)
        # Q_lo is always computed: at κ=0 it is not used for pricing, but the disagreement must
        # stay traceable (otherwise spread is identically 0 at κ=0)
        Qlo = np.minimum.reduce([Qs[c] for c in active]) if len(active) > 1 else Qmean
        Q = ((1.0 - kappa) * Qmean + kappa * Qlo) if kappa > 0 else Qmean
        Qm = np.where(allow, Q, -1e9)
        Vn = Qm.max(1)
        d = float(np.abs(Vn - V).max())
        V = Vn
        if d < tol:
            break

    def _tab(M: np.ndarray) -> Policy:
        out: Policy = {}
        for si, (qa, qp) in enumerate(T.states):
            va = T.movesA[si]
            n = len(va)
            out[(qa, qp)] = {va[i]: float(M[si, i]) for i in range(n)}
        return out

    q_mean, q_lo = _tab(Qmean), _tab(Qlo)
    Qrisk = (1.0 - kappa) * Qmean + kappa * Qlo
    q_risk = _tab(Qrisk)
    q_channels = {c: _tab(Qs[c]) for c in names}

    policy: Policy = {}
    for si, (qa, qp) in enumerate(T.states):
        va = T.movesA[si]
        n = len(va)
        q = np.where(allow[si, :n], Qrisk[si, :n], -1e9)
        best = float(q.max())
        idx = [i for i in range(n) if q[i] >= best - 1e-9]
        policy[(qa, qp)] = {va[i]: 1.0 / len(idx) for i in idx}

    values = {(qa, qp): float(V[si]) for si, (qa, qp) in enumerate(T.states)}
    gaps = np.array([float(np.mean(Qmean[si, :len(T.movesA[si])]
                                - Qlo[si, :len(T.movesA[si])]))
                     for si in range(S)])
    return ChannelBRResult(
        mode=mode, gamma=gamma, kappa=kappa, weights=w, policy=policy,
        values=values, q_risk=q_risk, q_mean=q_mean, q_lo=q_lo,
        q_channels=q_channels,
        meta={"sweeps": sweeps, "channels": names,
              "mean_spread": float(gaps.mean()) if S else 0.0})
