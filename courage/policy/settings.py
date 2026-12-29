"""Game settings: difficulty and style (both adjustable).

Design goal: once the solver produces the "optimal policy", this layer adjusts performance
at runtime; the two are decoupled.

Difficulty difficulty ∈ [0,1]:
    1.0 = always play the policy's optimal move
    0.0 = fully uniform random (weakest)
    in between = play according to the policy with probability d, random with probability
                 1-d (an approximate "mistake rate" knob)

Style style: apply a multiplicative bias to the policy and renormalise (the solver itself
is untouched).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

# move → multiplicative weight (>1 encourages, <1 suppresses)
STYLE_BIAS: Dict[str, Dict[str, float]] = {
    "balanced": {},
    "aggressive": {
        "馒头": 1.3, "双馒": 1.3, "雷切": 1.3, "螺旋环": 1.25, "咏春": 1.25,
        "防御": 0.6, "跳": 0.7,
    },
    "defensive": {
        "防御": 1.5, "跳": 1.35, "吐气": 1.1,
        "馒头": 0.7, "双馒": 0.7, "雷切": 0.6, "螺旋环": 0.6, "咏春": 0.6,
    },
    "gambler": {
        "螺旋环": 1.5, "咏春": 1.6, "防御": 0.4, "跳": 0.5, "吐气": 0.6,
    },
    "thinker": {
        "防御": 1.2, "跳": 1.1, "咏春": 1.05, "无气拨": 1.0,
    },
}


@dataclass
class PlaySettings:
    difficulty: float = 1.0
    style: str = "balanced"
    # Extra random noise ∈ [0,1]: one more uniform mix on top of the difficulty mix,
    # mainly to break long cycles such as low-qi / no-qi-deflect (e.g. mode1).
    noise: float = 0.0

    def clamped_difficulty(self) -> float:
        return min(1.0, max(0.0, float(self.difficulty)))

    def clamped_noise(self) -> float:
        return min(1.0, max(0.0, float(self.noise)))


def apply_settings(policy: Dict[str, float], legal: List[str],
                   settings: PlaySettings) -> Dict[str, float]:
    """Turn the solver policy into the final move distribution (style bias + difficulty mix + noise)."""
    bias = STYLE_BIAS.get(settings.style, {})
    p = {}
    for m in legal:
        p[m] = max(float(policy.get(m, 0.0)), 0.0) * bias.get(m, 1.0)
    s = sum(p.values())
    if s <= 1e-12:
        p = {m: 1.0 for m in legal}
        s = float(len(legal))
    p = {m: v / s for m, v in p.items()}

    u = 1.0 / len(legal)
    d = settings.clamped_difficulty()
    q = {m: d * p[m] + (1.0 - d) * u for m in legal}

    nz = settings.clamped_noise()
    if nz > 0.0:
        q = {m: (1.0 - nz) * q[m] + nz * u for m in legal}

    t = sum(q.values())
    return {m: v / t for m, v in q.items()}


# Default off-policy random noise per mode. Both modes stay at 0.0: mode 1 (no-qi deflect)
# was measured at 0.3 to cost 11-14pp of win rate at (0,0) (13 patterns, 20/30 games per
# pattern: 0.981 -> 0.842 and 0.967 -> 0.872) with no timeout benefit (0 timeouts either way),
# so the extra noise is not worth it. Kept as a per-mode table in case a mode needs a
# different default later.
DEFAULT_NOISE_BY_MODE: Dict[int, float] = {0: 0.0, 1: 0.0}
