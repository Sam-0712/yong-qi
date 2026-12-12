"""Channel mixture: exponential weighting by predictive likelihood (Hedge / Bayesian model averaging), replacing the hard switch.

Why `hybrid_model.HybridOpponentModel` was replaced
---------------------------------------------------
The hard switch (pick one of two by the type posterior's top/mass) has three quantified problems (see tools/bench.py):

1. **Worse than both channels.** On the out-of-set ``strong`` opponent and in low-qi endgames:
   ``type`` 0.086, ``context`` 0.252, while the hard switch is **1.053** regret/game.
   The reason is that the gate flips back and forth with history, so the policy it produces equals neither A nor B,
   and with path dependence an early wrong step keeps amplifying in later states.

2. **The criterion does not measure trustworthiness.** ``known_mass ≈ 1 - w_random`` is almost constant,
   and ``top_known < 0.25`` is always true under a uniform prior (1/9) -- the actual behaviour is "always use context
   at the start, always flip back to type after a few observations", which has nothing to do with "which one should I trust".

3. **It can be reverse-engineered.** The gate is a deterministic function of history, so the opponent can play a few
   moves and push the AI onto the weaker channel.

Alternative
-----------
Both channels output, every turn, **a distribution over the same legal set**, so this is a standard expert aggregation
problem: weight them exponentially by each one's actual predictive performance, then **mix** (rather than select).

    log w_c ← decay · log w_c + eta · log p_c(b_obs)
    p(m)    = Σ_c w_c · p_c(m) / Σ_c w_c

With ``eta=1, decay=1`` this is exactly Bayesian model averaging (under the assumptions that "the opponent is fixed
and the channels are mutually exclusive and exhaustive"). ``prior_mix`` leaves a tiny probability floor for every
channel, so that one coincidence cannot kill a channel permanently -- which matters for non-stationary opponents.

Adding ``uniform`` as an **explicit channel** is deliberate: against a truly random opponent the correct answer is the
uniform distribution, and the hard switch never had that option (it could only pick among a few confident wrong answers).
Measured on ``random``: ``type`` 0.83 / ``context`` 0.87 regret/game, while ``hand`` (approximately uniform)
is only 0.42 -- what was missing is exactly this channel.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

from ..core.rules import get_valid_moves, next_qi

# Experiment switches (used by tools/exp_routing.py). All off by default => weights and decisions are bit-for-bit identical to the old version.
#   hist_gain : gain a of the history accumulation term (see ``MixtureOpponentModel.hist_gain``);
#               None => use the ``decay`` passed to the constructor (and keep the old [0,1] clamp).
#   router    : callable(diag) -> {channel: weight}, priced by "decision quality" instead of "predictive likelihood".
#   route_lam : routing strength λ, final weights ∝ w_bayes^(1-λ) · w_route^λ.
RUNTIME: Dict[str, object] = {"hist_gain": None, "router": None, "route_lam": 1.0}


def channel_diag(dists: Dict[str, Dict[str, float]],
                 logw: Dict[str, float], w: Dict[str, float],
                 qa: int, qp: int, steps: int) -> Dict[str, object]:
    """Compress "what each channel says about the current move" into a set of trainable raw feature material.

    Only **raw material** is provided, no concrete feature encoding: encoding (standardization / interaction terms) is
    the router's job, so that training and online serving run the same code and there is no train/serve skew.
    """
    ent: Dict[str, float] = {}
    for c, d in dists.items():
        s = sum(d.values())
        n = max(len(d), 2)
        if s <= 1e-12:
            ent[c] = 0.0
            continue
        h = -sum((p / s) * math.log(max(p / s, 1e-12)) for p in d.values() if p > 0)
        ent[c] = h / math.log(n)                      # normalized to [0,1]
    tvs: Dict[Tuple[str, str], float] = {}
    live = [c for c in dists if dists[c]]
    for i, ci in enumerate(live):
        for cj in live[i + 1:]:
            a, b = dists[ci], dists[cj]
            keys = set(a) | set(b)
            tvs[(ci, cj)] = 0.5 * sum(abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in keys)
    return {"names": live, "H": ent, "tv": tvs,
            "logw": dict(logw), "w": dict(w),
            "qa": qa, "qp": qp, "steps": steps}


class UniformChannel:
    """'I have no idea' is a legitimate hypothesis too.

    For a random opponent it is the exact model; for any other opponent it gives the most conservative BR, which is
    exactly what to do when information is insufficient. Without it, aggregation could only distribute weight among a
    few confident wrong answers.
    """

    name = "uniform"
    steps = 0

    def reset(self) -> None:
        pass

    def observe(self, *a) -> None:
        pass

    def opp_weights(self, qa: int, qp: int, legal: List[str],
                    last_own: Optional[str] = None) -> Dict[str, float]:
        if not legal:
            return {}
        u = 1.0 / len(legal)
        return {m: u for m in legal}


class BeliefChannel:
    """Adapt ``BeliefTracker`` to the unified channel interface (it does not take qa, a historical leftover)."""

    name = "hand"

    def __init__(self, belief):
        self.belief = belief
        self.passive = True          # the agent is responsible for observe; no duplicate update here

    def reset(self) -> None:
        pass

    def observe(self, *a) -> None:
        pass

    def opp_weights(self, qa: int, qp: int, legal: List[str],
                    last_own: Optional[str] = None) -> Dict[str, float]:
        return self.belief.opp_weights(legal, last_own=last_own)


class MixtureOpponentModel:
    """Exponentially weighted channel mixture. Interface aligned with ``OpponentTypeModel`` / ``ContextOpponentModel``."""

    def __init__(self, channels: Dict[str, object],
                 passive: Tuple[str, ...] = (),
                 eta: float = 1.0, decay: float = 1.0,
                 prior_mix: float = 0.02, p_floor: float = 0.01,
                 null_weight: float = 0.4, mode: int = 0,
                 hist_gain: Optional[float] = None):
        if not channels:
            raise ValueError("at least one channel is required")
        self.channels = dict(channels)
        self.names = list(self.channels)
        self.passive = set(passive) | {k for k, v in self.channels.items()
                                       if getattr(v, "passive", False)}
        self.eta = float(eta)
        self.decay = min(1.0, max(0.0, float(decay)))
        # Gain a of the history accumulation term: logw ← a·logw + eta·log p.
        # a<1 forgets faster (non-stationary), a>1 is like doubling "one judgement" over and over (it quickly degenerates
        # into winner-take-all, see the temperature grid in tools/exp_routing.py). a=decay matches the old version.
        hg = RUNTIME.get("hist_gain") if hist_gain is None else hist_gain
        self.hist_gain = self.decay if hg is None else max(0.0, float(hg))
        self.prior_mix = min(1.0, max(0.0, float(prior_mix)))
        self.p_floor = max(1e-6, float(p_floor))
        self.mode = mode
        # The prior leans towards the "no structure" null hypothesis: the opponent is treated as uniform until proven
        # structured. This is both the statistical convention (no evidence, do not reject the null) and the conservative
        # choice for decisions: uniform BR maximizes the worst case, and over-committing to a wrong channel is asymmetrically costly.
        self.null_weight = min(1.0, max(0.0, float(null_weight)))
        self.prior = self._make_prior()
        self.logw: Dict[str, float] = {}
        self.prev_own: Optional[str] = None
        self.steps = 0
        self.ll: Dict[str, float] = {}
        # The "next decision state" implied by the previous observation, plus the raw feature material of the latest
        # decision. Used only for routing/diagnostics, not part of the mixture.
        self._next: Optional[Tuple[int, int]] = None
        self.last_diag: Optional[Dict[str, object]] = None
        self._reset_weights()

    def _make_prior(self) -> Dict[str, float]:
        k = len(self.names)
        has_null = "uniform" in self.names
        if not has_null or k == 1:
            return {c: 1.0 / k for c in self.names}
        rest = (1.0 - self.null_weight) / (k - 1)
        return {c: (self.null_weight if c == "uniform" else rest)
                for c in self.names}

    def _reset_weights(self) -> None:
        self.logw = {c: math.log(max(self.prior[c], 1e-9)) for c in self.names}
        self.ll = {c: 0.0 for c in self.names}

    # ── lifecycle ──
    def reset(self) -> None:
        for c in self.channels.values():
            fn = getattr(c, "reset", None)
            if callable(fn):
                fn()
        self._reset_weights()
        self.prev_own = None
        self.steps = 0
        self._next = None
        self.last_diag = None

    # ── weights ──
    def weights(self) -> Dict[str, float]:
        if not self.logw:
            return {}
        mx = max(self.logw.values())
        w = {c: math.exp(v - mx) for c, v in self.logw.items()}
        s = sum(w.values())
        w = {c: v / s for c, v in w.items()} if s > 1e-12 else \
            {c: 1.0 / len(w) for c in w}
        if self.prior_mix > 0:
            k = len(w)
            w = {c: (1.0 - self.prior_mix) * v + self.prior_mix / k
                 for c, v in w.items()}
        return w

    def _mix(self, dists: Dict[str, Dict[str, float]], w: Dict[str, float],
             legal: List[str]) -> Dict[str, float]:
        acc = {m: 0.0 for m in legal}
        for c, d in dists.items():
            wc = w.get(c, 0.0)
            if wc <= 1e-9:
                continue
            for m, v in d.items():
                if m in acc:
                    acc[m] += wc * v
        s = sum(acc.values())
        if s <= 1e-12:
            u = 1.0 / len(legal) if legal else 0.0
            return {m: u for m in legal}
        return {m: v / s for m, v in acc.items()}

    # ── observation: score every channel first, then update them ──
    def observe(self, qa: int, qp: int, own_move: str, opp_move: str) -> None:
        legal = get_valid_moves(qp, mode=self.mode)
        if legal:
            for c, ch in self.channels.items():
                try:
                    d = ch.opp_weights(qa, qp, legal, last_own=self.prev_own)
                except TypeError:                       # legacy signature compatibility
                    d = ch.opp_weights(legal, last_own=self.prev_own)
                p = max(float(d.get(opp_move, 0.0)), self.p_floor)
                self.ll[c] = self.ll.get(c, 0.0) - math.log(p)
                self.logw[c] = (self.hist_gain * self.logw[c]
                                + self.eta * math.log(p))
            # subtract the common drift to prevent numerical overflow (weights only look at relative values)
            shift = max(self.logw.values())
            if abs(shift) > 1e-12:
                self.logw = {c: v - shift for c, v in self.logw.items()}

        for c, ch in self.channels.items():
            if c in self.passive:
                continue
            fn = getattr(ch, "observe", None)
            if callable(fn):
                fn(qa, qp, own_move, opp_move)
        self.prev_own = own_move
        self._next = (next_qi(qa, own_move), next_qi(qp, opp_move))
        self.steps += 1

    # ── inference ──
    def _channel_dists(self, qa: int, qp: int, legal: List[str],
                       last_own: Optional[str]) -> Dict[str, Dict[str, float]]:
        out: Dict[str, Dict[str, float]] = {}
        for c, ch in self.channels.items():
            try:
                out[c] = ch.opp_weights(qa, qp, legal, last_own=last_own)
            except TypeError:
                out[c] = ch.opp_weights(legal, last_own=last_own)
        return out

    def opp_weights(self, qa: int, qp: int, legal: List[str],
                    last_own: Optional[str] = None) -> Dict[str, float]:
        if not legal:
            return {}
        lo = self.prev_own if last_own is None else last_own
        dists = self._channel_dists(qa, qp, legal, lo)
        return self._mix(dists, self.weights(), legal)

    def channel_policies(self, states, last_own: Optional[str] = None
                         ) -> Tuple[Dict[str, Dict], Dict[str, float]]:
        """Split the opponent model over the 36 states by channel, for use by ``solvers/br_channels.py``.

        Returns ``({channel: {(qa,qp): {move: p}}}, channel weights)``. Risk pricing needs a **per-channel
        Q**, so it must not be mixed first here in ``opp_weights`` -- that would lose the information.
        """
        lo = self.prev_own if last_own is None else last_own
        out: Dict[str, Dict] = {c: {} for c in self.names}
        probe: Optional[Dict[str, Dict[str, float]]] = None
        pqa = pqp = -1                     # use -1 as a sentinel when the first-move state is unknown
        for qa, qp in states:
            legal = get_valid_moves(qp, mode=self.mode)
            if not legal:
                continue
            dists = self._channel_dists(qa, qp, legal, lo)
            for c in self.names:
                out[c][(qa, qp)] = dists[c]
            # the raw feature material is the disagreement shape of the "current decision state" cell (falls back to the first cell when unknown)
            if probe is None or (qa, qp) == self._next:
                probe = dists
                pqa, pqp = qa, qp
        w = self.weights()
        if probe:
            self.last_diag = channel_diag(probe, self.logw, w, pqa, pqp, self.steps)
            return out, self._route(self.last_diag)
        self.last_diag = None
        return out, w

    def _route(self, diag: Dict[str, object]) -> Dict[str, float]:
        """Rewrite the channel weights according to the router's "whom to trust".

        ``w ∝ w_bayes^(1-λ)·w_route^λ``: λ=0 degenerates bit-for-bit to the Bayesian weights (default),
        λ=1 follows the router completely. A geometric mean rather than a linear blend is used so that "Bayes is
        already certain while the router only has a weak opinion" is not flattened by a linear average.
        """
        w = dict(diag["w"])                                    # type: ignore[arg-type]
        fn = RUNTIME.get("router")
        if not callable(fn):
            return w
        try:
            rw = fn(diag) or {}
        except Exception:                                      # a routing failure must not affect decisions
            return w
        lam = float(RUNTIME.get("route_lam") or 0.0)
        if lam <= 0 or not rw:
            return w
        acc: Dict[str, float] = {}
        for c in self.names:
            pb = max(float(w.get(c, 0.0)), 1e-12)
            pr = max(float(rw.get(c, 0.0)), 1e-12)
            acc[c] = math.exp((1.0 - lam) * math.log(pb) + lam * math.log(pr))
        s = sum(acc.values())
        return {c: v / s for c, v in acc.items()} if s > 1e-12 else w

    # ── diagnostics / trace ──
    def breakdown(self, qa: int, qp: int, legal: List[str],
                  last_own: Optional[str] = None
                  ) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]]]:
        """Return (channel weights, per-channel distributions), expanded turn by turn by tools/trace.py."""
        lo = self.prev_own if last_own is None else last_own
        return self.weights(), self._channel_dists(qa, qp, legal, lo)

    def summary(self) -> str:
        w = self.weights()
        parts = []
        for c in self.names:
            avg = self.ll.get(c, 0.0) / self.steps if self.steps else 0.0
            parts.append(f"{c}:w={w[c]:.2f},ll={avg:.3f}")
        return "  ".join(parts)
