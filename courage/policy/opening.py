"""Opening book: decide the opening-move distribution from win rates of large-scale simulated games (the 5.x form of the 3.0 idea).

Why not use analytic BR to pick the opening move:
  BR is a **deterministic argmax**, so with no history it puts all probability on one move.
  Once the opponent notices (a human needs only a few games), it can eat that move with a
  fixed script — measured, 防御→吐气→吐气→咏春 went 20/20 against the old version.

Approach (keeping 3.0's Monte Carlo tuning):
  1. Run K games for each legal opening move (playing the real policy afterwards) to get
     that opening's score rate;
  2. Laplacian smoothing + temperature softening → probability distribution;
  3. Sample the move ⇒ every move is possible, good moves dominate, and it **cannot be
     scripted**;
  4. Cross-game statistics can lightly bias this distribution (opponent opening preference /
     our opening score against that opponent).

The opening distribution is itself analyzable: an opponent who repeatedly opens with the same
move has a stable opening tendency.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ..core.rules import MOVE_CATEGORY, MOVES_ATTR


def _norm(d: Dict[str, float]) -> Dict[str, float]:
    s = sum(max(v, 0.0) for v in d.values())
    if s <= 0:
        n = len(d) or 1
        return {k: 1.0 / n for k in d}
    return {k: max(v, 0.0) / s for k, v in d.items()}


@dataclass
class OpeningBook:
    """Opening-move probability table. probs is the "base distribution"; opponent bias and randomness are layered on at sampling time."""

    probs: Dict[str, float]
    meta: Dict[str, Any] = field(default_factory=dict)

    # ── sampling ──
    def dist(self, legal: List[str],
             opp_open: Optional[Dict[str, float]] = None,
             opp_weight: float = 0.8, eps: float = 0.04) -> Dict[str, float]:
        """The actual opening-move probability distribution (the last step before sampling).

        Split out so evaluation can read "how much probability this move originally had" —
        regret computed on expectations is more stable than on the actually sampled move
        (it removes the agent's own sampling noise).
        """
        legal = [m for m in legal if m]
        if not legal:
            return {}
        p = {m: max(float(self.probs.get(m, 0.0)), 0.0) for m in legal}
        if sum(p.values()) <= 0:                     # none of these moves in the table → uniform
            p = {m: 1.0 for m in legal}
        p = _norm(p)
        if eps > 0:
            u = 1.0 / len(legal)
            p = {m: (1.0 - eps) * p[m] + eps * u for m in legal}

        if opp_open:
            q = _norm({m: float(opp_open.get(m, 0.0)) for m in legal})
            w = max(0.0, min(1.0, opp_weight))
            p = {m: (1.0 - w) * p[m] + w * q.get(m, 0.0) for m in legal}
            p = _norm(p)
        return p

    def sample(self, legal: List[str], rng: Optional[random.Random] = None,
               opp_open: Optional[Dict[str, float]] = None,
               opp_weight: float = 0.8, eps: float = 0.04) -> Optional[str]:
        """Sample an opening move from the distribution.

        eps         : mix with the uniform distribution, guaranteeing "any legal move can appear".
        opp_open    : opponent's opening tendency from cross-game statistics; lightly biased
                      by first-round expected payoff.
        opp_weight  : bias strength (0 disables it).
        """
        rng = rng or random.Random()
        p = self.dist(legal, opp_open=opp_open, opp_weight=opp_weight, eps=eps)
        legal = list(p)
        if not legal:
            return None

        r = rng.random()
        cum = 0.0
        last = legal[-1]
        for m in legal:
            last = m
            cum += p[m]
            if r <= cum:
                return m
        return last

    def tilt_by_scores(self, scores: Dict[str, float], strength: float = 1.0,
                       eps: float = 0.04) -> "OpeningBook":
        """Re-rank the distribution by "our measured opening score against one opponent" (for cross-game learning).

        The score rate is in [0,1]; use exp(λ·(score-0.5)) as a multiplicative bias, then mix
        with uniform so it never degenerates into determinism (the anti-scripting floor).
        """
        p = dict(self.probs)
        for m, s in scores.items():
            if m in p:
                p[m] *= math.exp(strength * (float(s) - 0.5))
        legal = list(p)
        p = _norm(p)
        if eps > 0:
            u = 1.0 / len(legal)
            p = {m: (1.0 - eps) * p[m] + eps * u for m in legal}
        return OpeningBook(p, dict(self.meta))

    # ── serialization ──
    def to_dict(self) -> Dict[str, Any]:
        return {"probs": self.probs, "meta": self.meta}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "OpeningBook":
        return cls({k: float(v) for k, v in d.get("probs", {}).items()},
                   dict(d.get("meta", {})))


def scores_to_probs(scores: Dict[str, float], temp: float = 0.12,
                    eps: float = 0.04) -> Dict[str, float]:
    """Score rate → opening probability (temperature softening + uniform mixing)."""
    if not scores:
        return {}
    mx = max(scores.values())
    w = {m: math.exp((s - mx) / max(temp, 1e-6)) for m, s in scores.items()}
    p = _norm(w)
    if eps > 0:
        u = 1.0 / len(p)
        p = {m: (1.0 - eps) * v + eps * u for m, v in p.items()}
    return _norm(p)


DEFAULT_BOOK_NAME = "opening_mode0.json"

# Built-in "safe opening" distribution (fallback when there is no trained artifact).
# Basis: at 3 qi no move can break through 防御 (def3), so the opening 防御 cannot lose this
# round; the remaining mass only creates randomness (to avoid being scripted), it is not the
# primary choice.
_SAFE_WEIGHTS = {
    "防御": 0.70, "双馒": 0.13, "雷切": 0.08,
    "吐气": 0.06, "馒头": 0.02, "跳": 0.01, "无气拨": 0.05,
}


def safe_book(legal: List[str], eps: float = 0.02) -> OpeningBook:
    """Built-in safe opening book: trimmed to legal, renormalised, guaranteeing every move a tiny probability."""
    p = {m: _SAFE_WEIGHTS.get(m, 0.02) for m in legal}
    p = _norm(p)
    if eps > 0:
        u = 1.0 / len(p)
        p = {m: (1.0 - eps) * v + eps * u for m, v in p.items()}
    return OpeningBook(_norm(p), {"source": "builtin-safe"})


STYLE_OPENING = {
    # Style = prior preference over "move categories"; multiplied by the MC score then normalised.
    # It only expresses "how this style wants to play"; the actual numbers are still decided by large-sample games.
    "balanced":   {"attack": 1.0, "heavy": 1.0, "defense": 1.55, "dodge": 0.5, "exhale": 1.0, "noqi": 0.5},
    "aggressive": {"attack": 1.6, "heavy": 1.3, "defense": 0.85, "dodge": 0.4, "exhale": 0.8, "noqi": 0.5},
    "defensive":  {"attack": 0.6, "heavy": 0.6, "defense": 2.1, "dodge": 1.2, "exhale": 1.1, "noqi": 0.6},
    "gambler":    {"attack": 1.35, "heavy": 2.0, "defense": 0.75, "dodge": 0.6, "exhale": 0.7, "noqi": 0.5},
    "thinker":    {"attack": 1.05, "heavy": 0.9, "defense": 1.75, "dodge": 0.8, "exhale": 1.3, "noqi": 0.5},
}

_CAT_OF = MOVE_CATEGORY          # defined in core/rules.py, shared with factors/context/style


def build_style_book(scores: Dict[str, float], style: str = "balanced",
                     temp: float = 0.12, eps: float = 0.04,
                     start_qi: int = 3, dump_cap: float = 0.20) -> OpeningBook:
    """MC score × style prior → the opening distribution for that style.

    scores is the measured score rate of "continuing this game with this move under this
    style"; first soften with softmax, then multiply by the style's preference over move
    categories, and finally mix with the uniform distribution (so every move stays possible).

    dump_cap: **cap on the share of moves that burn all qi at the opening (e.g. 雷切 at 3 qi)**.
    The reason is unrelated to style: after burning all qi, the next round has no attacking
    option at all (at 0 qi only 吐气/防御/跳), which amounts to voluntarily giving up the tempo
    — measured, this branch always loses. A style may be aggressive, but should not be
    suicidal.
    """
    if not scores:
        return uniform_book([])
    mx = max(scores.values())
    base = {m: math.exp((s - mx) / max(temp, 1e-6)) for m, s in scores.items()}
    w = STYLE_OPENING.get(style, {})
    p = {m: v * w.get(_CAT_OF.get(m, "attack"), 1.0) for m, v in base.items()}
    p = _norm(p)

    # Cap moves that burn all qi; the excess is redistributed proportionally to the other moves
    # (at mode=1 starting from 0 qi every cost is 0, so no cap is applied)
    if dump_cap is not None and 0 < dump_cap < 1 and start_qi > 0:
        risky = [m for m in p
                 if MOVES_ATTR.get(m, [0])[0] >= start_qi and MOVES_ATTR.get(m, [0])[0] > 0]
        excess = sum(max(0.0, p[m] - dump_cap) for m in risky)
        if excess > 1e-9:
            for m in risky:
                p[m] = min(p[m], dump_cap)
            others = [m for m in p if m not in risky]
            tot = sum(p[m] for m in others)
            if tot > 1e-9:
                for m in others:
                    p[m] += excess * p[m] / tot

    p = _norm(p)
    if eps > 0:
        u = 1.0 / len(p)
        p = {m: (1.0 - eps) * v + eps * u for m, v in p.items()}
    return OpeningBook(_norm(p), {"style": style, "scores": dict(scores),
                                  "temp": temp, "eps": eps, "dump_cap": dump_cap})


def style_book_name(mode: int, style: str) -> str:
    return f"opening_mode{mode}_{style}.json"


def load_style_book(legal: List[str], mode: int, style: str) -> OpeningBook:
    """Load the opening book by style; if it is missing, use the built-in safe distribution (weighted by style)."""
    book = load_opening_book(style_book_name(mode, style))
    if book is None:
        base = safe_book(legal)
        w = STYLE_OPENING.get(style, {})
        p = {m: base.probs[m] * w.get(_CAT_OF.get(m, "attack"), 1.0) for m in legal}
        return OpeningBook(_norm(p), {"source": "builtin-safe", "style": style})
    trimmed = {m: book.probs.get(m, 0.0) for m in legal}
    if sum(trimmed.values()) <= 1e-9:
        return safe_book(legal)
    return OpeningBook(_norm(trimmed), dict(book.meta))


def load_or_safe(legal: List[str], name: str = DEFAULT_BOOK_NAME) -> OpeningBook:
    """Prefer the trained opening book; fall back to the built-in safe distribution if it is missing."""
    book = load_opening_book(name)
    if book is None:
        return safe_book(legal)
    trimmed = {m: book.probs.get(m, 0.0) for m in legal}
    if sum(trimmed.values()) <= 1e-9:
        return safe_book(legal)
    return OpeningBook(_norm(trimmed), dict(book.meta))


def load_opening_book(name: str = DEFAULT_BOOK_NAME) -> Optional[OpeningBook]:
    from ..storage.artifacts import load_json
    blob = load_json(name)
    return OpeningBook.from_dict(blob) if blob else None


def uniform_book(moves: List[str]) -> OpeningBook:
    return OpeningBook({m: 1.0 / len(moves) for m in moves},
                       {"source": "uniform"})
