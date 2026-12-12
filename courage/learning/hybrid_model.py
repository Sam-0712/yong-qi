"""Single opponent-model interface: type posterior + context learning model.

Why a mixture is needed:
- The type posterior is very accurate on fixed scripts (converter/4-move/2-move/mirror), but degrades toward random
  on out-of-set styles / low-qi alternation;
- the context learning model can recognize cycles/styles ((1,1) alternation goes from 0/50 to 50/50),
  but is weak on policies such as converter that depend on the full legal set.

Switching rule (one mechanism, no multi-level routing):
  the top type of the type posterior is clear and is not random/low-confidence -> use the type posterior;
  otherwise (top=random, max weight < min_type_weight, no type model) -> use the context model.
"""

from __future__ import annotations

from typing import Dict, List, Optional


class HybridOpponentModel:
    def __init__(self, type_model=None, context_model=None,
                 unknown_types=("random",), min_known_mass: float = 0.5,
                 min_top_known: float = 0.25):
        self.type_model = type_model
        self.context_model = context_model
        self.unknown_types = set(unknown_types)
        self.min_known_mass = float(min_known_mass)
        self.min_top_known = float(min_top_known)

    def reset(self) -> None:
        if self.type_model is not None:
            self.type_model.reset()
        if self.context_model is not None:
            self.context_model.reset()

    def observe(self, qa: int, qp: int, own_move: str, opp_move: str) -> None:
        if self.type_model is not None:
            self.type_model.observe(qa, qp, own_move, opp_move)
        if self.context_model is not None:
            self.context_model.observe(qa, qp, own_move, opp_move)

    def _use_context(self) -> bool:
        if self.context_model is None:
            return False
        if self.type_model is None:
            return True
        # The type posterior has global weights w: look at "total known-type mass" and "strongest known type",
        # not just top1. Otherwise converter/4-move gets hurt whenever random ranks first.
        w = getattr(self.type_model, "w", None)
        if isinstance(w, dict) and w:
            known = {t: v for t, v in w.items() if t not in self.unknown_types}
            known_mass = sum(known.values())
            top_known = max(known.values()) if known else 0.0
            return known_mass < self.min_known_mass or top_known < self.min_top_known
        # fall back to the old rule when there is no weight interface
        if hasattr(self.type_model, "top_types"):
            top = self.type_model.top_types(1)
            if top:
                name, wt = top[0]
                return name in self.unknown_types or wt < self.min_known_mass
        return False

    def opp_weights(self, qa: int, qp: int, legal: List[str],
                    last_own: Optional[str] = None) -> Dict[str, float]:
        if self._use_context():
            return self.context_model.opp_weights(qa, qp, legal, last_own)
        return self.type_model.opp_weights(qa, qp, legal, last_own)
