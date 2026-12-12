"""Opponent library: the single source of truth for **patterns**.

Terminology split (the core of this refactor; see the comparison table in ``bots/style_profiles.py``):

- **style**: overall attack/defense preference, low-dimensional, parameterisable, depends
  only on the current state → in ``style_profiles.py``. Real humans are closer to this kind.
- **pattern**: one specific idea or local set position, usually phase-dependent (round count,
  own previous move, our previous move) → in this file, using ``needs`` to state exactly which
  phases it reads.

``needs`` is not just metadata: it determines how far the exact oracle's
(``solvers/aug_mdp.py``) state space has to be expanded. ``()`` = pure state function, 36 cells
are enough; ``("t",)`` = depends on the round count (4-hand/2-hand patterns); ``("own_last",)``
= depends on the opponent's own previous move (low-qi alternation); ``("opp_last",)`` = depends
on our previous move (mirror/anti-jump). **Anything with non-empty needs cannot be expressed by
"style parameters".**

Why this file exists: the same batch of opponent policies used to be written out in three
places, and they had already drifted apart —
  1. corpus generation   ``tools/gen_corpus.py`` (once had _pressure/_alternate_low/_exploit4/_two/_converter)
  2. type-posterior lib  ``courage/learning/type_model.py`` (once had EXPLOIT4 + two/exploit4/converter)
  3. evaluation opponents ``tools/win_policy.py`` (once had _strong + 4-hand/2-hand/converter)
The type posterior's "assume the opponent is script X" and evaluation's "what actually runs is
script Y" must be the same object, otherwise the hit rate / win rate measured is about something
else.

Each entry provides two interfaces:
  ``make_opponent(name, seed)``  → an ``act/observe/reset`` game object (samples moves)
  ``OPPONENTS[name].policy(...)`` → given a phase, returns ``{move: prob}`` (for the exact oracle)

⚠ Three easily-confused "converters":
  ``converter`` / ``two``(t>=2) : ``converter_policy``, **inside** the type-posterior set
  ``strong``                    : the old ``win_policy._strong`` — requires "one move beats
                                  every legal move" to count as a kill, more conservative than
                                  converter_policy, **not inside** the type set, classified as an
                                  "out-of-set stress-test opponent" (``ood=True``).
Both are kept on purpose: one is a training assumption, the other is an out-of-distribution exam.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

from ..core.rules import MOVES_ATTR, get_valid_moves, judge
from .scripts import bots_by_name, sample_policy

# Note: this module must not import anything under courage.learning — learning/__init__
# imports type_model, and type_model in turn imports this module, which would create a
# circular import. So the definition of the "rational converter" lives in this file and is
# exposed from here directly.

# 4-hand pattern (the user pattern); the order is the first four moves.
EXPLOIT4: List[str] = ["防御", "吐气", "吐气", "咏春"]

# Index value for "previous move": 0 means None (game start), 1..9 map to MOVES.
LAST_MAX = 10

# Pattern kind, only for reports and documentation, not used in computation
KIND_STYLE = "style"        # pure global preference, in theory expressible by style parameters
KIND_PATTERN = "pattern"    # has an idea/set position, phase-dependent
KIND_BASELINE = "baseline"  # unstructured


# ── utilities ──

def _uniform(legal: List[str]) -> Dict[str, float]:
    u = 1.0 / len(legal) if legal else 0.0
    return {m: u for m in legal}


def _norm(d: Dict[str, float], legal: List[str]) -> Dict[str, float]:
    p = {m: max(float(d.get(m, 0.0)), 0.0) for m in legal}
    s = sum(p.values())
    return {m: v / s for m, v in p.items()} if s > 1e-12 else _uniform(legal)


def _dist_of(ret, legal: List[str]) -> Dict[str, float]:
    """Script return value → distribution. A dict is normalised directly; a single move that is
    illegal falls back to the first legal move.

    The fallback must be **deterministic**: the old corpus generator and the old evaluation
    script always used ``legal[0]``, only the type posterior used a uniform distribution. The
    sole outlier among the three copies is unified here — the trigger is extremely rare (only
    when the move the script asks for is illegal because there is not enough qi).
    """
    if isinstance(ret, dict):
        return _norm(ret, legal)
    if not legal:
        return {}
    if ret in legal:
        return {ret: 1.0}
    return {legal[0]: 1.0}


# ── rational converter ──
#
# Why it is needed (measured): pure BR + a static belief wins 0% against the "rational
# converter" — the opponent only has to keep playing safe moves (charge qi while we cannot
# reach it, strike when it can one-shot, otherwise defend), wait for us to burn all our qi,
# and then harvest us; it can punch straight through us. Yet it wins 100% against a bot that
# only ever plays one way. The equilibrium policy gets about 48% against the same opponent
# (the theoretical value of the symmetric game), showing it is not "unbeatable" but that
# **the pattern can be targeted**.
#
# π_converter follows purely from the rules, with no hand-tuned probabilities:
#   1. If some move beats **all** our legal moves → play it (a true kill);
#   2. else if 吐气 cannot be beaten by any of our moves → charge qi (zero risk, best value);
#   3. else among the moves that "cannot lose" pick the one with the highest defense/attack;
#   4. not even a safe move left → grit the teeth and play the highest attack.

def expectation(b: str, own_legal: List[str]) -> float:
    """If we play uniformly, the opponent's average payoff from playing b (+1 win / 0 draw / -1 loss)."""
    if not own_legal:
        return 0.0
    return sum(judge(b, a) for a in own_legal) / len(own_legal)


def converter_policy(opp_legal: List[str], own_legal: List[str]) -> Dict[str, float]:
    """An opponent model that "cashes in its advantage".

    The old version required "one move beats **all** our legal moves" to count as a kill,
    which misjudges low-qi positions: with (our qi 0, opponent qi 4), 螺旋环 punches through
    吐气/防御 but not 跳 (跳 only loses to 雷切/咏春). So the old version concluded "no kill" →
    went off to charge qi, completely masking the fact that "our 0 qi is being harvested",
    which is why V(0,·) was systematically overestimated.

    The new version ranks by **average payoff**: as long as this move can reliably hit us
    (EV>0), play it. That is the correct picture of "the opponent exploits my weakness".
    """
    if not opp_legal:
        return {}
    # 1. True kill (beats everything) — the cheapest one
    kills = [b for b in opp_legal if all(judge(b, a) == 1 for a in own_legal)]
    if kills:
        best = min(kills, key=lambda m: MOVES_ATTR[m][0])
        return {best: 1.0}

    # 2. Can get a positive payoff → keep both "cashing in the advantage" postures at once:
    #    the cheapest move (throttle type: 馒头/双馒, punches through low-defense moves for
    #    only 1~2 qi) and the strongest move (harvest type: 雷切/螺旋环, punches through
    #    high defense in one go).
    evs = {b: expectation(b, own_legal) for b in opp_legal}
    if max(evs.values()) > 1e-9:
        cands = [b for b in opp_legal if evs[b] > 1e-9]
        cheap = min(cands, key=lambda m: (MOVES_ATTR[m][0], -evs[m]))
        strong = max(cands, key=lambda m: (evs[m], -MOVES_ATTR[m][0]))
        if cheap == strong:
            return {cheap: 1.0}
        return {cheap: 0.5, strong: 0.5}

    # 3. Cannot reach us (we have a universal block) → charging qi is best value, then high
    #    defense at low cost
    if "吐气" in opp_legal:
        return {"吐气": 1.0}
    best = max(opp_legal, key=lambda m: (MOVES_ATTR[m][2], -MOVES_ATTR[m][0]))
    return {best: 1.0}


# ── concrete patterns ──

def pressure(own: int, opp: int, t: int = 0,
             own_last: Optional[str] = None, opp_last: Optional[str] = None) -> str:
    """Dispersed small-attack pressure: 双馒 if possible, else 馒头, else 吐气. Looks only at its own qi."""
    legal = get_valid_moves(own, mode=0)
    if own >= 2 and "双馒" in legal:
        return "双馒"
    if own >= 1 and "馒头" in legal:
        return "馒头"
    if "吐气" in legal:
        return "吐气"
    return "防御"


def alternate_low(own: int, opp: int, t: int = 0,
                  own_last: Optional[str] = None, opp_last: Optional[str] = None) -> str:
    """Low-qi alternation: when both sides have <=2 qi, alternate between 吐气/馒头 (depends on its own previous move), otherwise turtle up."""
    legal = get_valid_moves(own, mode=0)
    if own <= 2 and opp <= 2:
        if own_last == "吐气" and "馒头" in legal:
            return "馒头"
        if own_last == "馒头" and "吐气" in legal:
            return "吐气"
        return "吐气" if "吐气" in legal else "防御"
    return "防御" if "防御" in legal else ("跳" if "跳" in legal else "吐气")


def exploit4(own: int, opp: int, t: int = 0,
             own_last: Optional[str] = None, opp_last: Optional[str] = None) -> str:
    """4-hand pattern: the first four moves are fixed, afterwards 咏春 on full qi, else 吐气. Depends on the round count."""
    legal = get_valid_moves(own, mode=0)
    want = EXPLOIT4[t] if t < len(EXPLOIT4) else ("咏春" if own >= 5 else "吐气")
    return want if want in legal else "吐气"


def two(own: int, opp: int, t: int = 0,
        own_last: Optional[str] = None, opp_last: Optional[str] = None):
    """2-hand pattern: 防御→馒头, then switch to the rational converter."""
    if t == 0:
        return "防御"
    if t == 1:
        return "馒头" if "馒头" in get_valid_moves(own, mode=0) else "防御"
    return converter_policy(get_valid_moves(own, mode=0), get_valid_moves(opp, mode=0))


def converter(own: int, opp: int, t: int = 0,
              own_last: Optional[str] = None, opp_last: Optional[str] = None):
    """Rational converter (inside the type set): charges qi / harvests when the opponent is helpless."""
    return converter_policy(get_valid_moves(own, mode=0), get_valid_moves(opp, mode=0))


def strong(own: int, opp: int, t: int = 0,
           own_last: Optional[str] = None, opp_last: Optional[str] = None) -> str:
    """The old ``win_policy._strong``: a more conservative converter, an **out-of-set** stress-test opponent.

    Difference from ``converter_policy``: only "a move that beats all our legal moves" counts as
    a kill, otherwise it prefers charging qi / high defense. In low-qi positions it
    underestimates the opponent's harvesting ability.
    """
    vb = get_valid_moves(own, mode=0)
    ours = get_valid_moves(opp, mode=0)
    kills = [b for b in vb if all(judge(b, a) == 1 for a in ours)]
    if kills:
        return min(kills, key=lambda m: MOVES_ATTR[m][0])
    safe = [b for b in vb if not any(judge(a, b) == 1 for a in ours)]
    if not safe:
        return max(vb, key=lambda m: MOVES_ATTR[m][1])
    if "吐气" in safe:
        return "吐气"
    return max(safe, key=lambda m: (MOVES_ATTR[m][2], MOVES_ATTR[m][1]))


# ── registry ──

@dataclass(frozen=True)
class OpponentSpec:
    """One opponent pattern: a script function or a ready-made bot, plus the phases it depends on and its classification."""

    name: str
    fn: Optional[Callable] = None
    bot: Optional[str] = None
    needs: Tuple[str, ...] = ()
    kind: str = KIND_PATTERN
    label: str = ""
    ood: bool = False           # True = not inside the type posterior's type set
    note: str = ""

    def policy(self, own: int, opp: int, t: int = 0,
               own_last: Optional[str] = None, opp_last: Optional[str] = None,
               mode: int = 0) -> Dict[str, float]:
        """Given a phase, return this pattern's move distribution.

        own/opp are from **that opponent's own** perspective (own = its own qi). Both
        evaluation and the oracle go through here, so "how the opponent will move" has a
        single definition.
        """
        legal = get_valid_moves(own, mode=mode)
        if not legal:
            return {}
        if self.bot is not None:
            bot = bots_by_name[self.bot]
            return _norm(bot.policy(own, opp, mode=mode, last_opp=opp_last), legal)
        if self.fn is None:
            return _uniform(legal)
        return _dist_of(self.fn(own, opp, t, own_last, opp_last), legal)


OPPONENTS: Dict[str, OpponentSpec] = {
    # pure global preference (approximable by style parameters)
    "turtle": OpponentSpec("turtle", bot="turtle", kind=KIND_STYLE, label="turtle"),
    "defensive": OpponentSpec("defensive", bot="defensive", kind=KIND_STYLE,
                              label="defensive"),
    "aggressive": OpponentSpec("aggressive", bot="aggressive", kind=KIND_STYLE,
                               label="aggressive"),
    # has an idea / set position
    "cycler": OpponentSpec("cycler", bot="cycler", kind=KIND_PATTERN, label="cycler"),
    "mirror": OpponentSpec("mirror", bot="mirror", needs=("opp_last",),
                           label="mirror"),
    "anti_jump": OpponentSpec("anti_jump", bot="anti_jump", needs=("opp_last",),
                              label="anti_jump"),
    "two": OpponentSpec("two", fn=two, needs=("t",), label="user-2-hand"),
    "exploit4": OpponentSpec("exploit4", fn=exploit4, needs=("t",), label="user-4-hand"),
    "converter": OpponentSpec("converter", fn=converter, label="converter (in-set)"),
    "pressure": OpponentSpec("pressure", fn=pressure, label="dispersed pressure"),
    "alternate_low": OpponentSpec("alternate_low", fn=alternate_low,
                                  needs=("own_last",), label="low-qi alternation"),
    # unstructured baseline
    "random": OpponentSpec("random", bot="random", kind=KIND_BASELINE, label="random"),
    # out-of-set stress tests
    "strong": OpponentSpec("strong", fn=strong, label="converter (OOD)", ood=True,
                           note="old win_policy._strong; requires beating every legal move to count as a kill"),
}

# Backwards-compatible old names (previously STYLES / StyleSpec / StyleAgent)
STYLES = OPPONENTS
StyleSpec = OpponentSpec

# The ones the type posterior uses by default (kept in sync with type_model.DEFAULT_TYPES)
TYPE_SET: Tuple[str, ...] = ("turtle", "defensive", "aggressive", "two",
                             "exploit4", "converter", "mirror", "cycler", "random")


def opponent(name: str) -> OpponentSpec:
    return OPPONENTS[name]


def policy_of(name: str, own: int, opp: int, t: int = 0,
              own_last: Optional[str] = None, opp_last: Optional[str] = None,
              mode: int = 0) -> Dict[str, float]:
    return OPPONENTS[name].policy(own, opp, t, own_last, opp_last, mode)


def names(include_ood: bool = True) -> List[str]:
    return [k for k, v in OPPONENTS.items() if include_ood or not v.ood]


def names_by_kind(kind: str) -> List[str]:
    return [k for k, v in OPPONENTS.items() if v.kind == kind]


# ── game objects ──

class OpponentAgent:
    """Wrap an OpponentSpec into an ``act/observe/reset`` game opponent."""

    def __init__(self, spec: OpponentSpec, rng: Optional[random.Random] = None,
                 mode: int = 0):
        self.spec = spec
        self.rng = rng or random.Random()
        self.mode = mode
        self.t = 0
        self.own_last: Optional[str] = None
        self.opp_last: Optional[str] = None

    def reset(self) -> None:
        self.t = 0
        self.own_last = None
        self.opp_last = None

    def dist(self, own: int, opp: int) -> Dict[str, float]:
        return self.spec.policy(own, opp, self.t, self.own_last, self.opp_last,
                                self.mode)

    def act(self, own: int, opp: int) -> str:
        d = self.dist(own, opp)
        if not d:
            legal = get_valid_moves(own, mode=self.mode)
            return legal[0] if legal else "吐气"
        if len(d) == 1:                 # deterministic script: do not consume random numbers, keep the stream unchanged
            return next(iter(d))
        return sample_policy(d, self.rng)

    def observe(self, own: int, opp: int, own_move: str, opp_move: str) -> None:
        self.own_last = own_move
        self.opp_last = opp_move
        self.t += 1

    def __repr__(self) -> str:
        return f"<OpponentAgent {self.spec.name}>"


StyleAgent = OpponentAgent        # backwards-compatible old name


def make_opponent(name: str, seed: int = 0, mode: int = 0) -> OpponentAgent:
    return OpponentAgent(OPPONENTS[name], random.Random(seed), mode)


make_agent = make_opponent        # backwards-compatible old name
