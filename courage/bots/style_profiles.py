"""Style: overall attack/defense preference — low-dimensional, state-independent, parameterisable.

First separate the two concepts (the code used to call both "style", which was the real source
of confusion):

====================  ==========================================================  ==================================
Concept               Meaning                                                     What it looks like in code
====================  ==========================================================  ==================================
**style**             Preferred ratio of overall attack/defense (incl. 跳 and      5 weights (this module)
                      qi charging). Low-dimensional, no "idea", depends only on
                      the current state. Real humans are closer to this kind:
                      they have a tendency, not a script.                         ``StyleProfile``
**pattern**           One specific idea or local set position, usually            ``bots/opponents.py``
                      phase-dependent: 防御 on move 1 then switch to attack /
                      alternate 吐气-馒头 at low qi / harvest when possible /
                      copy your previous move.                                    ``OpponentSpec.needs``
====================  ==========================================================  ==================================

This is not a wording issue but the difference in **whether it can be learned**:

- A style is a **parameter-estimation** problem: after a few games you can already estimate
  "he attacks about 60% of the time", with high sample efficiency, and it generalises
  naturally to opponents never seen before — it does not require the opponent to belong to a
  known set.
- A pattern is a **model-selection / sequence-prediction** problem: it can only be indexed by
  phase (round count, both sides' previous move), has low sample efficiency, and only works
  for patterns already seen.

Their roles in evaluation also differ: the pattern library tests "can we beat the known
patterns", while sampled styles test "can we beat tendencies we have **never seen**" — the
latter is the real out-of-distribution exam against humans.

Note: `profile_policy` in this module is a move distribution **derived from the weights**
(uniform within a category); it contains no "idea". Anything that needs history/rounds to
decide does not belong to style.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from ..core.rules import CATEGORY_NAMES, MOVE_CATEGORY, get_valid_moves

# Order of the style dimensions (noqi is only meaningful in the no-qi-deflect mode; it is given 0 when sampling)
STYLE_DIMS: List[str] = ["attack", "heavy", "defense", "dodge", "exhale"]


@dataclass(frozen=True)
class StyleProfile:
    """One style = preference weights over five categories (may be unnormalised; normalise on use)."""

    attack: float = 1.0
    heavy: float = 1.0
    defense: float = 1.0
    dodge: float = 1.0
    exhale: float = 1.0

    # ── basic operations ──
    def as_dict(self) -> Dict[str, float]:
        return {d: float(getattr(self, d)) for d in STYLE_DIMS}

    def normalized(self) -> Dict[str, float]:
        d = {k: max(0.0, v) for k, v in self.as_dict().items()}
        s = sum(d.values())
        if s <= 1e-12:
            return {k: 1.0 / len(d) for k in d}
        return {k: v / s for k, v in d.items()}

    def tilted(self, factor: float = 1.0) -> "StyleProfile":
        """Sharpen/flatten overall: factor>1 is more extreme, <1 is closer to uniform."""
        n = self.normalized()
        p = {k: max(v, 1e-6) ** factor for k, v in n.items()}
        s = sum(p.values())
        return StyleProfile(**{k: p[k] / s for k in STYLE_DIMS})

    def label(self) -> str:
        """Human-readable label: take the strongest and the weakest dimension."""
        n = self.normalized()
        order = sorted(n.items(), key=lambda kv: -kv[1])
        return f"{order[0][0]}-main/{order[-1][0]}-weak"

    def key(self) -> str:
        return "atk%.2f-heavy%.2f-def%.2f-dodge%.2f-exh%.2f" % tuple(
            self.normalized()[d] for d in STYLE_DIMS)

    def to_dict(self) -> Dict[str, float]:
        return {"kind": "style", **self.as_dict()}


# Uniform style = "no preference", equivalent to near-uniform at the move level (but not exactly; see profile_policy)
BALANCED = StyleProfile()

# A few typical styles, for comparison (they are not "patterns": none of them looks at history)
CLASSIC: Dict[str, StyleProfile] = {
    "style_turtle": StyleProfile(attack=0.2, heavy=0.1, defense=6.0,
                                 dodge=2.0, exhale=1.0),
    "style_guard": StyleProfile(attack=1.0, heavy=0.5, defense=4.0,
                                dodge=2.0, exhale=1.0),
    "style_press": StyleProfile(attack=5.0, heavy=2.0, defense=1.0,
                                dodge=0.5, exhale=1.0),
    "style_heavy": StyleProfile(attack=2.0, heavy=4.0, defense=1.5,
                                dodge=0.5, exhale=1.0),
    "style_evasive": StyleProfile(attack=1.5, heavy=0.5, defense=2.0,
                                  dodge=4.0, exhale=1.5),
    "style_battery": StyleProfile(attack=1.0, heavy=1.0, defense=2.0,
                                  dodge=1.0, exhale=4.0),
}


def profile_policy(profile: StyleProfile, own: int, opp: int = 0,
                   mode: int = 0) -> Dict[str, float]:
    """Style → move distribution in that state.

    Only one step: **spread the category preference over the legal set, uniformly within a
    category**.
        p(m) ∝ w[cat(m)] / #{legal moves in the same category}
    This way a style of "60% attack" really is 60% attack, instead of being quietly skewed by
    the size of the legal set because one category has 3 moves and another only 1.

    There is **no** history/round-dependent branch here — anything with branches would not be
    a style.
    """
    legal = get_valid_moves(own, mode=mode)
    if not legal:
        return {}
    w = profile.normalized()
    count: Dict[str, int] = {}
    for m in legal:
        c = MOVE_CATEGORY.get(m, "attack")
        count[c] = count.get(c, 0) + 1
    p = {}
    for m in legal:
        c = MOVE_CATEGORY.get(m, "attack")
        p[m] = max(w.get(c, 0.0), 0.0) / max(count[c], 1)
    s = sum(p.values())
    if s <= 1e-12:                      # all the preference falls on categories that are currently illegal
        u = 1.0 / len(legal)
        return {m: u for m in legal}
    return {m: v / s for m, v in p.items()}


def sample_profile(rng: random.Random, alpha: float = 1.0,
                   sharpness: Optional[float] = None) -> StyleProfile:
    """Draw a style from Dirichlet(alpha).

    The smaller ``alpha``, the more likely extreme styles (pure defense, pure attack); the
    larger, the closer to uniform. When ``sharpness`` is not None, apply one more power
    sharpening to the result.
    """
    g = [rng.gammavariate(max(alpha, 1e-3), 1.0) for _ in STYLE_DIMS]
    s = sum(g) or 1.0
    prof = StyleProfile(**{d: g[i] / s for i, d in enumerate(STYLE_DIMS)})
    if sharpness is not None:
        prof = prof.tilted(sharpness)
    return prof


def sample_zoo(n: int, seed: int = 0, alpha: float = 1.0,
               sharpness: Optional[float] = None) -> List[StyleProfile]:
    """A batch of "never-seen styles". Used for out-of-distribution generalisation tests."""
    rng = random.Random(seed)
    return [sample_profile(rng, alpha, sharpness) for _ in range(n)]


def style_spec_name(profile: StyleProfile) -> str:
    return "style:" + profile.key()


class StyleOpponent:
    """Wrap a StyleProfile into a ``needs=()`` opponent (for aug_mdp's exact oracle)."""

    needs: Sequence[str] = ()
    kind = "style"
    ood = True

    def __init__(self, profile: StyleProfile, name: str = ""):
        self.profile = profile
        self.name = name or style_spec_name(profile)
        self.label = f"style {profile.label()}"
        self.note = ""

    def policy(self, own: int, opp: int, t: int = 0,
               own_last: Optional[str] = None, opp_last: Optional[str] = None,
               mode: int = 0) -> Dict[str, float]:
        return profile_policy(self.profile, own, opp, mode=mode)


class StyleOpponentAgent:
    """Game object for a style opponent (act/observe/reset)."""

    def __init__(self, profile: StyleProfile, rng: Optional[random.Random] = None,
                 mode: int = 0):
        self.profile = profile
        self.rng = rng or random.Random()
        self.mode = mode

    def reset(self) -> None:
        pass

    def dist(self, own: int, opp: int) -> Dict[str, float]:
        return profile_policy(self.profile, own, opp, mode=self.mode)

    def act(self, own: int, opp: int) -> str:
        d = self.dist(own, opp)
        if not d:
            return "吐气"
        r = self.rng.random()
        cum = 0.0
        last = None
        for m, p in d.items():
            last = m
            cum += p
            if r <= cum:
                return m
        return last or "吐气"

    def observe(self, own: int, opp: int, own_move: str, opp_move: str) -> None:
        pass


def cats_of(move: str) -> str:
    return MOVE_CATEGORY.get(move, "attack")


__all__ = ["STYLE_DIMS", "CATEGORY_NAMES", "StyleProfile", "BALANCED", "CLASSIC",
           "profile_policy", "sample_profile", "sample_zoo", "StyleOpponent",
           "StyleOpponentAgent", "style_spec_name", "cats_of"]
