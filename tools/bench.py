"""Evaluation benchmark: per-decision regret + win rate with confidence intervals.

Why "win rate over 80 games" is not the acceptance criterion
------------------------------------------------------------
1. The standard error over 80 games is about 4.5 percentage points, so "80% vs 77% does not drop"
   is entirely inside the noise;
2. Win rate conflates three things: whether the opponent model is accurate, whether the opening
   distribution is good, and whether the cycle-breaking mechanism takes effect;
3. BR only cares about the argmax structure of Q; a model with an 80% hit rate can still rank the
   decisive cell backwards.

The two rulers of this tool
---------------------------
``regret`` (primary metric, zero noise)
    For each opponent, use ``solvers/aug_mdp`` to solve for the **exact value upper bound**
    ``V*`` on the augmented space of "the phase the opponent actually depends on", then
    compare it at the true state of each agent decision::

        regret = max_a Q(s,a) - Σ_a π_agent(a)·Q(s,a)

    It is "how much this decision lost at most"; it can be summed directly and can be
    localized to a specific state.
    Opening decisions (playing the opening book instead of BR) are tallied separately — that
    is a **deliberate safety cost**, not the same thing as opponent-model error; lumping them
    together would wrongly blame the model.

    ⚠ Two interpretation traps you must know:
    1. regret contains a **fixed shaping cost** (``step_cost``/``urgency``/``zero_penalty``
       make the objective the agent optimizes differ from true value; the same holds for the
       opening book). The absolute value is not "model error" and should only be compared
       **within the same opponent, across models**.
    2. **The sum of per-decision regret ≠ V* − realized return.** Each decision is benchmarked
       against "optimal from the current state under true values", so after one wrong step the
       subsequent states are charged again (double counting). It can exceed V* (a ready
       example: ``uniform`` has regret 1.578 > V* 0.725 on the style zoo). The ordering is
       still comparable, but do not read it as "how much win rate was lost".
``win`` (secondary metric)
    Paired deterministic seeding + Wilson 95% interval; use it only to see direction, never to
    resolve a 3-point difference.

Coverage: pattern and style are two different kinds of exam
-----------------------------------------------------------
**Patterns** come from ``courage/bots/opponents.py``: one specific idea or fixed set (4-play
routine, low-qi alternation, rational converter…), phase-dependent, declared via ``needs``.
Includes ``pressure`` (dispersed pressure), ``alternate_low`` (low-qi alternation) and the
``--start 1,1`` endgame, none of which previously had an entry point in the evaluation.
``strong`` is an out-of-set stress-test opponent. Drawback: 9 of the 13 were already inside
the type posterior's script library, so this is an **in-distribution test**.

**Styles** come from ``--zoo N``: global attack/defense preferences sampled from a Dirichlet
(``bots/style_profiles.py``). They have no script and ignore history, so they can hardly ever
equal some script exactly — this is the **out-of-distribution** exam, and closer to a real
human (a human has a tendency but no script).

Usage
-----
    python -m tools.bench                                  # 4 model configs × all patterns
    python -m tools.bench --models hybrid,type --games 40
    python -m tools.bench --styles converter,pressure,alternate_low --start 1,1
    python -m tools.bench --zoo 12 --games 30 --start 1,1 --opening off
    python -m tools.bench --belief encoder --models hybrid   # use the GRU encoder as the belief source
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import sys
import time
import unicodedata
from typing import Dict, List, Optional, Tuple

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from courage.bots.opponents import OPPONENTS, OpponentAgent, names
from courage.bots.style_profiles import StyleOpponent, sample_zoo
from courage.core.rules import MOVE_TO_IDX, judge, next_qi
from courage.pipeline import PlayerConfig, build_player
from courage.solvers.aug_mdp import AugSolution, oracle_for

CONTEXT_FILE = "data/artifacts/context_all.json"
ENCODER_FILE = "data/artifacts/encoder_gru.json"

# Experiment overrides (set from the CLI). Track artifacts land in data/experiments/; production artifacts are left alone.
OVERRIDE = {"context_file": CONTEXT_FILE, "opening_book": None}


# ── Model configs ──

MIX_TUNE = {"eta": 1.0, "decay": 1.0, "prior": 0.02, "null": 0.4, "kappa": 0.0}


def model_config(name: str, belief: str = "hand",
                 opening: str = "safe",
                 kappa: Optional[float] = None) -> PlayerConfig:
    """Differ only on the "opponent model channel"; everything else keeps the production default.

    ``opening="off"`` lets BR decide the opening move — when evaluating the opponent model the
    opening book should be turned off, otherwise the (3,3) opening is always taken over by the
    book and the model never gets a single decision opportunity (especially visible against
    opponents like converter that settle the game in one round).
    """
    ctx = OVERRIDE["context_file"]
    base = dict(belief_source=belief, encoder_file=ENCODER_FILE, seed=0,
                opening=opening, gate="switch")
    if name == "hand":
        return PlayerConfig(type_posterior=False, context_file="", **base)
    if name == "type":
        return PlayerConfig(type_posterior=True, context_file="", **base)
    if name == "context":
        return PlayerConfig(type_posterior=False, context_file=ctx, **base)
    if name == "hybrid":
        return PlayerConfig(type_posterior=True, context_file=ctx, **base)
    mix_kw = dict(gate="mix", mix_eta=MIX_TUNE["eta"],
                  mix_decay=MIX_TUNE["decay"], mix_prior=MIX_TUNE["prior"],
                  mix_null=MIX_TUNE["null"],
                  channel_kappa=MIX_TUNE["kappa"] if kappa is None else float(kappa))
    if name == "mix":
        # Exponentially weighted mixture: the four channels type + context + hand + uniform (the historical baseline)
        return PlayerConfig(type_posterior=True, context_file=ctx,
                            mix_hand=True, mix_uniform=True, **{**base, **mix_kw})
    if name == "uniform":
        # Baseline: opponent model = uniform (equivalent to maximizing the worst case); only the uniform channel
        return PlayerConfig(type_posterior=False, context_file="", mix_hand=False,
                            **{**base, "gate": "mix"})
    if name == "default":
        # Production default: PlayerConfig() itself (type + context + uniform, no hand)
        return PlayerConfig(belief_source=belief, encoder_file=ENCODER_FILE,
                            seed=0, opening=opening)
    if name == "lean":
        # Keep only the two structured channels (type + context), dropping uniform/hand.
        # Rationale: after context_v2, single-channel context scores 0.605 on the zoo, better than
        # 0.675 for the four-channel mixture; and type is stronger on defensive (0.417 vs 0.576) —
        # each of the two wins somewhere, so mixing the two is enough.
        return PlayerConfig(type_posterior=True, context_file=ctx,
                            mix_hand=False, mix_uniform=False,
                            **{**base, **mix_kw})
    if name == "mixnohand":
        # Ablation: drop the hand-written belief channel to see whether it contributes independently
        return PlayerConfig(type_posterior=True, context_file=ctx,
                            mix_hand=False, mix_uniform=True, **{**base, **mix_kw})
    raise SystemExit(f"Unknown model config: {name} (options: hand/type/context/hybrid/mix/mixnohand)")


MODELS = ["hand", "type", "context", "hybrid", "mix"]


# ── Statistics ──

def wilson(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """Wilson interval for a binomial proportion (more reliable than the normal approximation
    on small samples)."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


# ── Games ──

class Tally:
    """Accumulated statistics for one (model, style) pair."""

    __slots__ = ("games", "wins", "losses", "timeouts", "rounds",
                 "reg_sum", "reg_n", "open_sum", "open_n", "reg_by_state",
                 "spread_sum", "spread_n", "flip_n",
                 "sx", "sy", "sxx", "syy", "sxy", "corr_n")

    def __init__(self) -> None:
        self.games = 0
        self.wins = 0
        self.losses = 0
        self.timeouts = 0
        self.rounds: List[int] = []
        self.reg_sum = 0.0
        self.reg_n = 0
        self.open_sum = 0.0
        self.open_n = 0
        self.reg_by_state: Dict[Tuple[int, int], float] = {}
        # Channel-disagreement tracking: spread = mean over the moves at this step of "channel-mean Q − worst-channel Q"
        self.spread_sum = 0.0
        self.spread_n = 0
        self.flip_n = 0                      # number of decisions where κ changed the argmax
        self.sx = self.sy = 0.0
        self.sxx = self.syy = self.sxy = 0.0
        self.corr_n = 0

    def add_decision(self, spread: float, flip: bool, regret: float) -> None:
        self.spread_sum += spread
        self.spread_n += 1
        if flip:
            self.flip_n += 1
        self.sx += spread
        self.sy += regret
        self.sxx += spread * spread
        self.syy += regret * regret
        self.sxy += spread * regret
        self.corr_n += 1

    def add_result(self, result: int, rounds: int) -> None:
        self.games += 1
        self.rounds.append(rounds)
        if result == 1:
            self.wins += 1
        elif result == -1:
            self.losses += 1
        else:
            self.timeouts += 1

    @property
    def win_rate(self) -> float:
        return self.wins / self.games if self.games else 0.0

    @property
    def regret_per_decision(self) -> float:
        return self.reg_sum / self.reg_n if self.reg_n else 0.0

    @property
    def regret_per_game(self) -> float:
        """The value "left on the table" per game — a quantity comparable across models.

        More stable than ``regret/decision``: different models produce games of different
        lengths (a model that wins faster has fewer decision points and a different
        distribution of them), and averaging per decision is biased by that difference.
        """
        return self.reg_sum / self.games if self.games else 0.0

    @property
    def opening_cost(self) -> float:
        return self.open_sum / self.open_n if self.open_n else 0.0

    # ── Quantitative tracking of channel disagreement ──
    @property
    def mean_spread(self) -> float:
        """Mean disagreement: how much the channels differ on "what this move is worth"
        (Q lives in [-1,1], so this is ∈[0,2])."""
        return self.spread_sum / self.spread_n if self.spread_n else 0.0

    @property
    def flip_rate(self) -> float:
        """The share of cases where κ really changed the argmax — how often the disagreement
        reaches the level of "it would change the pick"."""
        return self.flip_n / self.spread_n if self.spread_n else 0.0

    @property
    def corr_spread_regret(self) -> float:
        """Correlation between disagreement and per-step regret: tests the hypothesis
        "big disagreement ⇒ big loss"."""
        n = self.corr_n
        if n < 3:
            return 0.0
        mx, my = self.sx / n, self.sy / n
        vx = self.sxx / n - mx * mx
        vy = self.syy / n - my * my
        if vx <= 1e-15 or vy <= 1e-15:
            return 0.0
        return (self.sxy / n - mx * my) / math.sqrt(vx * vy)

    def merge(self, other: "Tally") -> None:
        """Merge the statistics of another batch of games (the style zoo aggregates over
        "a batch of opponents")."""
        self.games += other.games
        self.wins += other.wins
        self.losses += other.losses
        self.timeouts += other.timeouts
        self.rounds.extend(other.rounds)
        self.reg_sum += other.reg_sum
        self.reg_n += other.reg_n
        self.open_sum += other.open_sum
        self.open_n += other.open_n
        for k, v in other.reg_by_state.items():
            self.reg_by_state[k] = self.reg_by_state.get(k, 0.0) + v
        self.spread_sum += other.spread_sum
        self.spread_n += other.spread_n
        self.flip_n += other.flip_n
        self.sx += other.sx
        self.sy += other.sy
        self.sxx += other.sxx
        self.syy += other.syy
        self.sxy += other.sxy
        self.corr_n += other.corr_n


def _seed_agent(agent, seed: int) -> None:
    target = getattr(agent, "agent", agent)
    if hasattr(target, "rng"):
        target.rng = random.Random(seed)


def play(ai, opp: OpponentAgent, oracle: Optional[AugSolution], cap: int,
         start: Tuple[int, int], seed: int, tally: Tally) -> None:
    """One game: same semantics as ``agents.run_duel``, plus per-decision regret recording."""
    inner = getattr(ai, "agent", ai)
    ai.reset()
    opp.reset()
    qa, qp = start
    al = bl = t = 0
    t_max = oracle.tables.t_max if oracle is not None else 0
    result, rounds = 0, cap

    for rnd in range(1, cap + 1):
        a = ai.act(qa, qp)
        info = getattr(inner, "last_info", None)
        b = opp.act(qp, qa)

        if oracle is not None:
            si = oracle.tables.index(qa, qp, al, bl, t)
            q = oracle.q_row_at(si)
            va = oracle.tables.movesA[si]
            best = float(q.max())
            dist = (info or {}).get("dist")
            if dist:
                got = sum(float(p) * float(q[va.index(m)])
                          for m, p in dist.items() if m in va)
            else:
                got = float(q[va.index(a)])
            gap = best - got
            if (info or {}).get("opening"):
                tally.open_sum += gap
                tally.open_n += 1
            else:
                tally.reg_sum += gap
                tally.reg_n += 1
                k = (qa, qp)
                tally.reg_by_state[k] = tally.reg_by_state.get(k, 0.0) + gap
                sp = (info or {}).get("spread") or {}
                if sp:
                    tally.add_decision(sum(sp.values()) / len(sp),
                                       bool((info or {}).get("flip")), gap)

        w = judge(a, b)
        ai.observe(qa, qp, a, b)
        opp.observe(qp, qa, b, a)
        if w != 0:
            result, rounds = w, rnd
            break
        qa, qp = next_qi(qa, a), next_qi(qp, b)
        al, bl = MOVE_TO_IDX[a], MOVE_TO_IDX[b]
        t = min(t + 1, t_max)

    tally.add_result(result, rounds)


def bench_spec(cfg: PlayerConfig, spec, games: int, cap: int,
               start: Tuple[int, int], seed: int,
               oracle: Optional[AugSolution]) -> Tally:
    """Play some games against one opponent (a pattern spec or a style spec).

    ``spec`` only needs ``policy(own, opp, t, own_last, opp_last, mode)`` and ``name``,
    so both ``OpponentSpec`` (pattern) and ``StyleOpponent`` (style) can be used directly.
    """
    ai = build_player(cfg)
    opp = OpponentAgent(spec, random.Random(0))
    tally = Tally()
    game_rng = random.Random(seed)
    for _ in range(games):
        gs = game_rng.randrange(1 << 30)
        _seed_agent(ai, gs * 2 + 1)
        _seed_agent(opp, gs * 2 + 2)
        play(ai, opp, oracle, cap, start, gs, tally)
    return tally


def bench_style(cfg: PlayerConfig, style_name: str, games: int, cap: int,
                start: Tuple[int, int], seed: int,
                oracle: Optional[AugSolution]) -> Tally:
    return bench_spec(cfg, OPPONENTS[style_name], games, cap, start, seed, oracle)


def bench_zoo(cfg: PlayerConfig, profiles, games: int, cap: int,
              start: Tuple[int, int], seed: int, with_regret: bool) -> Tuple[Tally, float]:
    """Run on **sampled styles** — this is the real out-of-distribution generalization test.

    Difference from the 13 hand-written patterns: 9 of those were already inside the type
    posterior's type set, so they are an in-distribution test. A style is a parametric family,
    so a sampled one can hardly ever equal some script exactly; what it tests is "the opponent
    has a tendency but is not in my script library" — i.e. a real human.
    """
    total = Tally()
    v_star = 0.0
    for i, prof in enumerate(profiles):
        spec = StyleOpponent(prof, name=f"zoo{i}")
        oracle = oracle_for(spec) if with_regret else None
        if oracle is not None:
            try:
                v_star += oracle.value(*_oracle_state(oracle, start))
            except KeyError:
                pass
        total.merge(bench_spec(cfg, spec, games, cap, start, seed + i * 7919, oracle))
    return total, (v_star / len(profiles) if profiles else 0.0)


# ── Report ──

def _phase_label(needs: Tuple[str, ...]) -> str:
    return "+".join({"al": "my last", "bl": "opp last", "t": "round"}[n] for n in needs) or "-"


def _row(model: str, name: str, label: str, needs: str, v_star: str,
         tally: Tally, ood: bool, seconds: float) -> dict:
    lo, hi = wilson(tally.wins, tally.games)
    return {
        "model": model,
        "style": name,
        "label": label,
        "needs": needs,
        "V_star": v_star,
        "ood": ood,
        "regret_per_decision": tally.regret_per_decision,
        "regret_per_game": tally.regret_per_game,
        "regret_total": tally.reg_sum,
        "regret_decisions": tally.reg_n,
        "opening_cost": tally.opening_cost,
        "win": tally.win_rate,
        "win_lo": lo,
        "win_hi": hi,
        "wins": tally.wins,
        "losses": tally.losses,
        "timeouts": tally.timeouts,
        "games": tally.games,
        "rounds": statistics.mean(tally.rounds) if tally.rounds else 0.0,
        "top_regret_state": _top_state(tally.reg_by_state),
        "mean_spread": tally.mean_spread,
        "flip_rate": tally.flip_rate,
        "corr_spread_regret": tally.corr_spread_regret,
        "spread_decisions": tally.spread_n,
        "seconds": round(seconds, 2),
    }


def rows_for(model: str, belief: str, style_list: List[str], games: int,
             cap: int, start: Tuple[int, int], seed: int,
             with_regret: bool, opening: str = "safe", zoo: int = 0,
             zoo_alpha: float = 1.0, zoo_sharp: float = 2.0) -> List[dict]:
    out = []
    cfg = model_config(model, belief, opening)
    for name in style_list:
        spec = OPPONENTS[name]
        oracle = oracle_for(spec) if with_regret else None
        t0 = time.time()
        tally = bench_style(cfg, name, games, cap, start, seed, oracle)
        star = ""
        if oracle is not None:
            try:
                star = f"{oracle.value(*_oracle_state(oracle, start)):.3f}"
            except KeyError:
                star = "?"
        out.append(_row(model, name, spec.label,
                        _phase_label(oracle.tables.needs) if oracle is not None else "-",
                        star, tally, spec.ood, time.time() - t0))

    if zoo > 0:
        profiles = sample_zoo(zoo, seed=seed, alpha=zoo_alpha, sharpness=zoo_sharp)
        t0 = time.time()
        tally, v_star = bench_zoo(cfg, profiles, games, cap, start, seed, with_regret)
        out.append(_row(model, "style zoo", f"sampled styles x{zoo}",
                        "-", f"{v_star:.3f}" if with_regret else "",
                        tally, True, time.time() - t0))
    return out


def _oracle_state(oracle: AugSolution, start: Tuple[int, int]) -> Tuple[int, ...]:
    """Coordinates of the starting state in the augmented space (t=0, no previous move)."""
    n = oracle.tables.needs
    vals = [(start[0]), (start[1])]
    vals.append(0 if "al" in n else 0)
    vals.append(0 if "bl" in n else 0)
    vals.append(0 if "t" in n else 0)
    return tuple(vals)  # type: ignore[return-value]


def print_track(rows: List[dict], model: str, kappa: float) -> None:
    """Quantitative tracking table for channel disagreement.

    Three quantities:
      spread  = mean over the moves at this step of "channel-mean Q − worst-channel Q" (Q∈[-1,1], so ∈[0,2])
      flip%   = the share of decisions where κ really changed the argmax — how often the disagreement
                is large enough to change the move picked
      r       = correlation between disagreement and per-step regret; if it is significantly positive,
                then "big disagreement ⇒ big loss", so pricing by disagreement is correct (rather than
                tacking on a risk coefficient by feel)
    """
    tracked = [r for r in rows if r["spread_decisions"] > 0]
    if not tracked:
        return
    print(f"\n--- Channel disagreement ({model}, kappa={kappa:g}) ---")
    cols = [("Opponent", 14, "left"), ("Disagree", 7, "right"), ("Flip%", 7, "right"),
            ("r(disagree,loss)", 13, "right"), ("Max-disagree state", 12, "left")]
    head = "".join(_pad(n, w, a) for n, w, a in cols)
    print(head)
    print("-" * _w(head))
    for r in tracked:
        vals = [r["style"], f"{r['mean_spread']:.3f}",
                f"{r['flip_rate']*100:.0f}%",
                f"{r['corr_spread_regret']:+.2f}", r["top_regret_state"]]
        print("".join(_pad(v, w, a) for v, (_, w, a) in zip(vals, cols)))


def _top_state(reg_by_state: Dict[Tuple[int, int], float]):
    if not reg_by_state:
        return ""
    (qa, qp), v = max(reg_by_state.items(), key=lambda kv: kv[1])
    return f"{qa},{qp}:{v:.2f}"


def _w(s: str) -> int:
    """Display width of a string (CJK counts as 2)."""
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in s)


def _pad(s: str, n: int, align: str = "left") -> str:
    gap = max(0, n - _w(str(s)))
    s = str(s)
    return (" " * gap + s) if align == "right" else (s + " " * gap)


def print_block(rows: List[dict], model: str, belief: str, games: int,
                start: Tuple[int, int], opening: str = "safe") -> None:
    print(f"\n=== Model {model:<8} belief {belief:<7} opening {opening:<4} "
          f"{games} games/style start {start[0]},{start[1]} ===")
    cols = [("Style", 14, "left"), ("Label", 16, "left"), ("Phase", 9, "left"),
            ("V*", 6, "right"), ("regret/game", 10, "right"),
            ("regret/decision", 12, "right"), ("Decisions", 6, "right"),
            ("Opening cost", 9, "right"), ("Win rate", 7, "right"),
            ("95%CI", 12, "right"), ("Rounds", 6, "right"), ("TO", 5, "right")]
    head = "".join(_pad(n, w, a) for n, w, a in cols)
    print(head)
    print("-" * _w(head))

    for r in rows:
        ci = f"[{r['win_lo']*100:.0f},{r['win_hi']*100:.0f}]"
        vals = [r["style"], r["label"], r["needs"], r["V_star"],
                f"{r['regret_per_game']:.4f}",
                f"{r['regret_per_decision']:.4f}", str(r["regret_decisions"]),
                f"{r['opening_cost']:.4f}",
                f"{r['win']*100:.0f}%", ci,
                f"{r['rounds']:.1f}", str(r["timeouts"])]
        print("".join(_pad(v, w, a) for v, (_, w, a) in zip(vals, cols)))

    if rows:
        tot_r = sum(r["regret_total"] for r in rows)
        tot_n = sum(r["regret_decisions"] for r in rows)
        gg = sum(r["games"] for r in rows)
        gw = sum(r["wins"] for r in rows)
        lo, hi = wilson(gw, gg)
        vals = ["Total", "", "", "",
                f"{(tot_r/gg if gg else 0):.4f}",
                f"{(tot_r/tot_n if tot_n else 0):.4f}", str(tot_n), "",
                f"{gw/gg*100 if gg else 0:.0f}%",
                f"[{lo*100:.0f},{hi*100:.0f}]", "", ""]
        print("".join(_pad(v, w, a) for v, (_, w, a) in zip(vals, cols)))


def main() -> None:
    ap = argparse.ArgumentParser(description="Courage (勇气) - per-decision evaluation benchmark")
    ap.add_argument("--models", default=",".join(MODELS),
                    help="Comma-separated: hand/type/context/hybrid")
    ap.add_argument("--styles", default="",
                    help="Comma-separated style names (default: all, including OOD)")
    ap.add_argument("--belief", default="hand", choices=["hand", "encoder"],
                    help="Belief source; encoder requires data/artifacts/encoder_gru.json")
    ap.add_argument("--games", type=int, default=40, help="Games per style")
    ap.add_argument("--cap", type=int, default=99, help="Fallback round cap (not a settlement limit)")
    ap.add_argument("--start", default="3,3", help="Starting qi, e.g. 1,1 for a low-qi endgame")
    ap.add_argument("--opening", default="safe", choices=["safe", "off"],
                    help="safe=production opening book (BR does not pick first move) / off=BR picks first move (for model evaluation)")
    ap.add_argument("--mix-eta", dest="mix_eta", type=float, default=1.0,
                    help="Temperature for exponential weighting (1=Bayesian model averaging, >1 separates faster)")
    ap.add_argument("--mix-decay", dest="mix_decay", type=float, default=1.0,
                    help="Channel-weight decay (<1 adapts to non-stationary opponents)")
    ap.add_argument("--mix-prior", dest="mix_prior", type=float, default=0.02,
                    help="Channel-weight floor, preventing a channel from being permanently killed")
    ap.add_argument("--mix-null", dest="mix_null", type=float, default=0.4,
                    help="Prior weight for the uniform channel (null hypothesis of no structure)")
    ap.add_argument("--kappa", type=float, default=0.0,
                    help="Disagreement pricing: Q=(1-kappa)*E_c[Q_c]+kappa*min_c Q_c (0=risk neutral)")
    ap.add_argument("--context-file", dest="context_file", default="",
                    help="Experimental context-model artifact (default: data/artifacts/context_all.json)")
    ap.add_argument("--zoo", type=int, default=0,
                    help="Sample N extra **style** opponents (OOD generalization test); 0=off")
    ap.add_argument("--zoo-alpha", dest="zoo_alpha", type=float, default=1.0,
                    help="Dirichlet concentration for style sampling (smaller = more extreme)")
    ap.add_argument("--zoo-sharp", dest="zoo_sharp", type=float, default=2.0,
                    help="Power sharpening of sampled styles (1=no change)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--no-regret", dest="no_regret", action="store_true",
                    help="Skip exact oracle (win rate only; win rate is noisy)")
    ap.add_argument("--json", default="", help="Also save results as JSON")
    args = ap.parse_args()

    style_list = ([s.strip() for s in args.styles.split(",") if s.strip()]
                  if args.styles else names(include_ood=True))
    unknown = [s for s in style_list if s not in OPPONENTS]
    if unknown:
        raise SystemExit(f"Unknown style: {unknown}; available: {sorted(OPPONENTS)}")
    start = tuple(int(x) for x in args.start.split(","))  # type: ignore[assignment]
    if len(start) != 2:
        raise SystemExit("--start needs two integers, e.g. 3,3")

    MIX_TUNE.update(eta=args.mix_eta, decay=args.mix_decay,
                    prior=args.mix_prior, null=args.mix_null, kappa=args.kappa)
    if args.context_file:
        OVERRIDE["context_file"] = args.context_file
    if args.belief == "encoder":
        p = os.path.join(_ROOT, ENCODER_FILE)
        if not os.path.exists(p):
            raise SystemExit(f"Missing encoder: {p}; run tools/repro.py --build or use --belief hand")

    t0 = time.time()
    all_rows: List[dict] = []
    for model in [m.strip() for m in args.models.split(",") if m.strip()]:
        rows = rows_for(model, args.belief, style_list, args.games, args.cap,
                        start, args.seed, with_regret=not args.no_regret,
                        opening=args.opening, zoo=args.zoo,
                        zoo_alpha=args.zoo_alpha, zoo_sharp=args.zoo_sharp)
        print_block(rows, model, args.belief, args.games, start, args.opening)
        print_track(rows, model, args.kappa)
        all_rows.extend(rows)

    row_names = style_list + (["style zoo"] if args.zoo > 0 else [])
    # Direct cross-model comparison (same style, same seed ⇒ pairable)
    if len(all_rows) and not args.no_regret:
        print("\n=== Opponent-model channel comparison (regret/game, lower is better) ===")
        models = [m.strip() for m in args.models.split(",") if m.strip()]
        head = _pad("Opponent", 14) + "".join(_pad(m, 12, "right") for m in models)
        print(head)
        print("-" * _w(head))
        for name in row_names:
            cells = []
            ood = False
            for m in models:
                r = next((x for x in all_rows
                          if x["model"] == m and x["style"] == name), None)
                if r is None:
                    cells.append(_pad("-", 12, "right"))
                    continue
                ood = ood or bool(r.get("ood"))
                cells.append(_pad(f"{r['regret_per_game']:.3f}", 12, "right"))
            print(_pad(name + ("*" if ood else ""), 14) + "".join(cells))
        print("  * = OOD: outside the type-posterior script library (strong / style zoo)")
        print("  style zoo = **styles** sampled from a Dirichlet (global attack/defense preference),")
        print("  unlike the 13 hand-written **patterns**, it tests 'an opponent with tendencies but no script' - closer to a human")
        zero_dec = [(r["model"], r["style"]) for r in all_rows
                    if r["regret_decisions"] == 0]
        if zero_dec:
            print(f"  WARNING: no BR decisions in these combinations (opening book took over): {zero_dec[:4]}")

    print(f"\nElapsed {time.time()-t0:.1f}s")

    if args.json:
        path = args.json if os.path.isabs(args.json) else os.path.join(_ROOT, args.json)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"args": vars(args), "rows": all_rows}, f,
                      ensure_ascii=False, indent=2)
        print(f"written {path}")


if __name__ == "__main__":
    main()
