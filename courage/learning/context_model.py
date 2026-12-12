"""Context opponent model: learn "the opponent's next move" from a large corpus of games, replacing hand-written type policies.

The model is a hierarchical n-gram / conditional count:
  full   : (opponent's last two moves, our last move, qa, qp[, round bucket])
  bigram : (opponent's last move, our last move, qa, qp[, round bucket])
  opp    : (opponent's last move, qp)
  qi     : (qa, qp)
  none   : uniform
Back off level by level; every level applies Laplace smoothing over the legal moves.

Two design flaws that used to make opponents such as pressure / converter -- which are told apart only by specific
moves -- unlearnable are now configurable (defaults keep the old behaviour, old artifacts still load as usual):

1. **Move granularity** (``moves``): the old version collapsed the 9 moves into 6 categories, which erased pressure's
   core distinction, "馒头 vs 双馒". ``moves="raw"`` uses the move itself.
2. **Count gating** (``gating``): the old version adopted a level as soon as its key existed with total>0, even if it
   had been seen only once -- a single sample could override a parent level estimated from tens of thousands of
   samples. With ``gating=λ>0`` it interpolates by sample count::

       p = (n·p_level + λ·p_parent) / (n + λ)

   λ=0 is exactly the old behaviour.
3. **History composition of the full level** (``hist``): ``both`` (old: opponent's two moves + our one move) /
   ``opp2`` (only the opponent's own history, so it does not drift at deployment when we change our pattern) /
   ``own2`` (only our history, the most fragile). **Our history is the source of train/deploy covariate shift**:
   "we" in the corpus is a bot, online it is a BR agent, so the keys shift wholesale.
4. **Round bucket** (``steps``): add a round-count bucket 0/1/2/3/4+ to the key, so that "first 4 moves fixed" scripts
   are representable.
   (Measured: no gain -- ``c2`` already implies time information, see data/experiments/ablation_*.json)
5. **Whether the full level contains qa** (``qa_full``): turning it off significantly reduces sparsity (equivalent to
   marginalizing over qa).

No silent compatibility with "brand-new features": artifacts carry ``version``/``feature`` fields, old artifacts (no
fields) are interpreted with legacy features (bit-for-bit identical to the old version), and a higher version raises
an explicit error.

Interface aligned with OpponentTypeModel (must not change):
  observe(qa, qp, own_move, opp_move)
  opp_weights(qa, qp, legal, last_own)
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

from .belief import CATEGORIES

LEVELS = ["full", "bigram", "opp", "qi", "none"]

# Artifact format version. Old artifacts have no such field -> read as v1 (legacy features, no gating).
FEATURE_VERSION = 2
LEGACY_FEATURE = {"moves": "cat", "steps": False, "qa_full": True,
                  "hist": "both"}


class ContextArtifactError(ValueError):
    """Raise an explicit error when the artifact is incompatible with the current feature definition, so that a wrong
    prediction is never returned silently."""


def _cat(move: Optional[str]) -> str:
    return CATEGORIES.get(move or "", "attack") if move else "-"


@dataclass(frozen=True)
class FeatureSpec:
    """Feature definition of the context key. Defaults = legacy (bit-for-bit compatible with old artifacts)."""

    moves: str = "cat"      # "cat"=6 categories (old) / "raw"=the 9 moves as-is
    steps: bool = False     # whether the key carries a round-count bucket 0/1/2/3/4+
    qa_full: bool = True    # whether the full level contains qa
    # History composition of the full level:
    #   both = opponent's last two moves + our last move (**old implementation**)
    #   opp2 = opponent's last two moves + opponent's last move (our history is ignored entirely, so no drift at deployment)
    #   own2 = our last two moves (the most fragile: our play differs from the bot in the corpus, so the key drifts)
    hist: str = "both"

    def __post_init__(self) -> None:
        if self.moves not in ("cat", "raw"):
            raise ContextArtifactError(f"unknown moves feature: {self.moves!r} (expected cat/raw)")
        if self.hist not in ("own2", "opp2", "both"):
            raise ContextArtifactError(f"unknown hist feature: {self.hist!r} (expected own2/opp2/both)")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, blob: Optional[dict]) -> "FeatureSpec":
        if not blob:
            return cls(**LEGACY_FEATURE)
        unknown = set(blob) - set(LEGACY_FEATURE)
        if unknown:
            raise ContextArtifactError(f"unknown feature fields: {sorted(unknown)}")
        return cls(**{**LEGACY_FEATURE, **blob})

    def token(self, move: Optional[str]) -> str:
        return move if self.moves == "raw" and move else _cat(move)


def _step_bucket(n: int) -> str:
    return f"s{min(max(n, 0), 4)}"


def context_keys(own_hist: List[str], opp_hist: List[str],
                 qa: int, qp: int,
                 feature: Optional[FeatureSpec] = None) -> List[Tuple[str, str]]:
    """Context keys shared by training and inference; the order is the backoff priority.

    ``own_hist`` is the history of the side making the prediction, ``opp_hist`` that of the other side (the one being
    predicted). When ``feature`` is not passed, legacy features are used (existing call sites need no change).
    """
    feat = feature or FeatureSpec()
    tk = feat.token
    c_opp = tk(opp_hist[-1]) if opp_hist else "-"
    c_own = tk(own_hist[-1]) if own_hist else "-"
    own2 = ",".join(tk(m) for m in own_hist[-2:]) if own_hist else "-"
    opp2 = ",".join(tk(m) for m in opp_hist[-2:]) if opp_hist else "-"
    if feat.hist == "own2":
        c2_hist, c_mid = own2, c_own
    elif feat.hist == "opp2":
        c2_hist, c_mid = opp2, c_opp
    else:
        c2_hist, c_mid = opp2, c_own
    sb = "|" + _step_bucket(len(own_hist)) if feat.steps else ""
    full_mid = f"{qa}" if feat.qa_full else ""
    full_parts = [c2_hist, c_mid] + ([full_mid] if full_mid else []) + [str(qp)]
    return [
        ("full", "|".join(full_parts) + sb),
        ("bigram", f"{c_opp}|{c_own}|{qa}|{qp}{sb}"),
        ("opp", f"{c_opp}|{qp}"),
        ("qi", f"{qa}|{qp}"),
        ("none", "-"),
    ]


class ContextOpponentModel:
    def __init__(self, counts: Optional[Dict[str, Dict[str, Dict[str, float]]]] = None,
                 smooth: float = 0.5, meta: Optional[dict] = None,
                 gating: float = 0.0,
                 feature: Optional[FeatureSpec] = None):
        self.counts = counts or {lv: {} for lv in LEVELS}
        self.smooth = max(1e-6, smooth)
        self.gating = max(0.0, gating)
        self.feature = feature or FeatureSpec()
        self.meta = meta or {}
        self.own: List[str] = []
        self.opp: List[str] = []
        self.last_own = None
        self.steps = 0

    def reset(self) -> None:
        self.own = []
        self.opp = []
        self.last_own = None
        self.steps = 0

    def observe(self, qa: int, qp: int, own_move: str, opp_move: str) -> None:
        self.own.append(own_move)
        self.opp.append(opp_move)
        self.last_own = own_move
        self.steps += 1

    # ── inference ──
    def _uniform(self, legal: List[str]) -> Dict[str, float]:
        u = 1.0 / len(legal)
        return {m: u for m in legal}

    def _smoothed(self, row: Dict[str, float], total: float,
                  legal: List[str]) -> Dict[str, float]:
        denom = total + self.smooth * len(legal)
        p = {m: (max(0.0, row.get(m, 0.0)) + self.smooth) / denom for m in legal}
        s = sum(p.values())
        return {m: v / s for m, v in p.items()}

    def _dist(self, keys: List[Tuple[str, str]], i: int,
              legal: List[str]) -> Dict[str, float]:
        """Solve the distribution starting at level i, interpolating towards the parent level by sample count."""
        if i >= len(keys) - 1:                      # none level
            return self._uniform(legal)
        level, key = keys[i]
        parent = self._dist(keys, i + 1, legal)
        row = self.counts.get(level, {}).get(key)
        if not row:
            return parent
        total = sum(max(0.0, row.get(m, 0.0)) for m in legal)
        if total <= 0:
            return parent
        p_level = self._smoothed(row, total, legal)
        if self.gating <= 0:
            return p_level
        w = total / (total + self.gating)
        return {m: w * p_level[m] + (1.0 - w) * parent[m] for m in legal}

    def opp_weights(self, qa: int, qp: int, legal: List[str],
                    last_own: Optional[str] = None) -> Dict[str, float]:
        if not legal:
            return {}
        keys = context_keys(self.own, self.opp, qa, qp, self.feature)
        return self._dist(keys, 0, legal)

    # ── serialization ──
    def to_dict(self) -> dict:
        return {"version": FEATURE_VERSION, "feature": self.feature.to_dict(),
                "gating": self.gating, "levels": self.counts,
                "smooth": self.smooth, "meta": self.meta}

    @classmethod
    def from_dict(cls, blob: dict) -> "ContextOpponentModel":
        ver = blob.get("version")
        if ver is None:
            # Old artifact: no feature/gating fields, read with legacy semantics (predictions match the old version).
            return cls(counts=blob.get("levels", {}),
                       smooth=float(blob.get("smooth", 0.5)),
                       gating=0.0,
                       feature=FeatureSpec(**LEGACY_FEATURE),
                       meta=blob.get("meta", {}))
        try:
            ver = int(ver)
        except (TypeError, ValueError):
            raise ContextArtifactError(f"unrecognised artifact version: {ver!r}") from None
        if ver > FEATURE_VERSION:
            raise ContextArtifactError(
                f"artifact version {ver} is newer than the supported "
                f"{FEATURE_VERSION}; upgrade courage.learning.context_model "
                f"or use an older artifact.")
        return cls(counts=blob.get("levels", {}),
                   smooth=float(blob.get("smooth", 0.5)),
                   gating=float(blob.get("gating", 0.0)),
                   feature=FeatureSpec.from_dict(blob.get("feature")),
                   meta=blob.get("meta", {}))

    @classmethod
    def load(cls, path: str) -> "ContextOpponentModel":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False)
