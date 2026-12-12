"""Unroll the decision process round by round: see whom the AI actually "believed", and where each
decision lost value.

`tools/bench.py` gives aggregate metrics (regret per game, win rate). But when a number gets
better or worse, we need to know **which step, which channel, which Q value** caused it —
otherwise tuning is blind tuning.

This tool plays one game (or several) and prints each round broken apart:

    opponent / model / starting qi / seed
    ───────────────────────────────
    R3  (1,1)  I played 吐气  vs 馒头  t=2
      channel weights  type 0.21  context 0.35  uniform 0.44
      type posterior   top3: converter .31 defensive .22 turtle .18
      channel predictions
        type    : 防御 .50 咏春 .50
        context : 馒头 .61 吐气 .22 防御 .17
        uniform : 吐气 .33 馒头 .33 防御 .33
      mixture    : 馒头 .44 防御 .30 吐气 .26
      Q          : 馒头 +0.930  防御 +0.902  吐气 -0.850
      BR         : 馒头 1.00
      chosen     : 馒头    opponent 吐气    → I win
      regret this step 0.0000

Usage
-----
    python -m tools.trace --style strong --model mix --start 1,1
    python -m tools.trace --style random --model mix --game 3 --wide
    python -m tools.trace --style defensive --model hybrid     # inspect the hard-switch gating decision
    python -m tools.trace --style strong --model type --no-regret --max-rounds 6
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import unicodedata
from typing import Dict, List, Optional, Tuple

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from courage.bots.opponents import OPPONENTS, OpponentAgent
from courage.bots.style_profiles import StyleOpponent, sample_zoo
from courage.core.rules import (IDX_TO_MOVE, MOVE_TO_IDX, get_valid_moves, judge,
                                next_qi)
from courage.pipeline import build_player
from courage.solvers.aug_mdp import AugSolution, oracle_for
from tools.bench import model_config


# ── Layout ──
def _w(s: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in s)


def _pad(s: str, n: int) -> str:
    return str(s) + " " * max(0, n - _w(str(s)))


def _top(dist: Dict[str, float], k: Optional[int] = None) -> str:
    items = sorted(dist.items(), key=lambda kv: -kv[1])
    if k is not None:
        items = items[:k]
    return "  ".join(f"{m} {v:.2f}" for m, v in items if v > 1e-6)


def _seed_agent(agent, seed: int) -> None:
    target = getattr(agent, "agent", agent)
    if hasattr(target, "rng"):
        target.rng = random.Random(seed)


# ── Single game ──
def run_game(ai, opp: StyleAgent, oracle: Optional[AugSolution], cap: int,
             start: Tuple[int, int], gs: int, verbose: bool, wide: bool,
             max_rounds: int) -> dict:
    inner = getattr(ai, "agent", ai)
    _seed_agent(ai, gs * 2 + 1)
    _seed_agent(opp, gs * 2 + 2)
    ai.reset()
    opp.reset()

    qa, qp = start
    al = bl = t = 0
    t_max = oracle.tables.t_max if oracle is not None else 0
    reg_sum, reg_n = 0.0, 0
    result, rounds = 0, cap

    if verbose:
        print(f"Opponent {opp.spec.name} ({getattr(opp.spec, 'label', '')})  "
              f"seed {gs}  start {qa},{qp}")
        print("  " + "─" * 78)

    for rnd in range(1, cap + 1):
        a = ai.act(qa, qp)
        info = getattr(inner, "last_info", None) or {}
        b = opp.act(qp, qa)

        # ── true value (exact oracle) ──
        gap = None
        best_move = None
        qrow: Dict[str, float] = {}
        if oracle is not None:
            si = oracle.tables.index(qa, qp, al, bl, t)
            q = oracle.q_row_at(si)
            va = oracle.tables.movesA[si]
            qrow = {m: float(q[i]) for i, m in enumerate(va)}
            best = max(qrow.values())
            best_move = max(qrow, key=lambda m: qrow[m])
            dist = info.get("dist") or {a: 1.0}
            got = sum(p * qrow.get(m, best) for m, p in dist.items())
            gap = best - got
            reg_sum += gap
            reg_n += 1

        if verbose and rnd <= max_rounds:
            _print_round(rnd, qa, qp, al, bl, t, inner, info, qrow,
                         best_move, a, b, gap, wide)

        w = judge(a, b)
        ai.observe(qa, qp, a, b)
        opp.observe(qp, qa, b, a)
        if w != 0:
            result, rounds = w, rnd
            if verbose:
                tag = "Win" if w == 1 else "Loss"
                print(f"  -> {tag} (round {rnd})")
            break
        qa, qp = next_qi(qa, a), next_qi(qp, b)
        al, bl = MOVE_TO_IDX[a], MOVE_TO_IDX[b]
        t = min(t + 1, t_max)
    else:
        if verbose:
            print(f"  -> draw/timeout (round cap {cap})")

    return {"result": result, "rounds": rounds, "regret": reg_sum,
            "decisions": reg_n}


def _print_round(rnd: int, qa: int, qp: int, al: int, bl: int, t: int,
                 inner, info: dict, qrow: Dict[str, float],
                 best_move: Optional[str], a: str, b: str,
                 gap: Optional[float], wide: bool) -> None:
    def mv(i: int) -> str:
        return IDX_TO_MOVE.get(i) or "-"

    print(f"R{rnd:<2} ({qa},{qp})  me {mv(al)} vs opp {mv(bl)}  t={t}"
          + ("   [opening book]" if info.get("opening") else ""))
    if info.get("loop_break"):
        print("      Anti-loop engaged: forced deviation from cycle")

    model = getattr(inner, "type_model", None)
    legal = get_valid_moves(qp, mode=0)

    # mixture channels: weights + per-channel predictions
    if model is not None and hasattr(model, "breakdown"):
        weights, dists = model.breakdown(qa, qp, legal)
        line = "  ".join(f"{c} {w:.2f}" for c, w in weights.items())
        print(f"    Channel weights   {line}")
        print("    Channel predictions (opponent next move)")
        for c, d in dists.items():
            print(f"      {_pad(c, 8)}: {_top(d, None if wide else 3)}")
        opp_mix = _top(model.opp_weights(qa, qp, legal), None if wide else 4)
        print(f"    Opponent mix: {opp_mix}")
        if getattr(model, "steps", 0):
            print(f"    Cumulative logloss  {model.summary()}")
    elif model is not None and hasattr(model, "_use_context"):
        # hard switch (HybridOpponentModel)
        pick = "context model" if model._use_context() else "type posterior"
        w = getattr(model.type_model, "w", None)
        top3 = ""
        if isinstance(w, dict) and w:
            top3 = "  ".join(f"{k} {v:.2f}" for k, v in
                             sorted(w.items(), key=lambda kv: -kv[1])[:3])
        print(f"    Gate       -> {pick}    top-3 type posterior: {top3}")
        opp_policy = _top(info.get("opp_policy", {}).get((qa, qp), {}),
                          None if wide else 4)
        print(f"    Opponent model: {opp_policy}")

    if qrow:
        qs = "  ".join(f"{m} {v:+.3f}" for m, v in
                       sorted(qrow.items(), key=lambda kv: -kv[1]))
        print(f"    Q (exact)  : {qs}")

    # channel-level Q and disagreement: quantitatively track "how much the channels actually disagree"
    qm = info.get("q_mean") or {}
    if qm:
        top = sorted(qm.items(), key=lambda kv: -kv[1])
        top = top if wide else top[:3]
        print("    Q (channel mean): " + "  ".join(f"{m} {v:+.3f}" for m, v in top))
        sp = info.get("spread") or {}
        if sp:
            sps = sorted(sp.items(), key=lambda kv: -kv[1])
            sps = sps if wide else sps[:3]
            print("    Q disagreement: " + "  ".join(f"{m} {v:.2f}" for m, v in sps))
        kappa = float(info.get("kappa") or 0.0)
        qr = info.get("q_risk") or {}
        if kappa > 0 and qr:
            top = sorted(qr.items(), key=lambda kv: -kv[1])
            top = top if wide else top[:3]
            print(f"    Q(κ={kappa:g})   : "
                  + "  ".join(f"{m} {v:+.3f}" for m, v in top)
                  + ("   <- flipped" if info.get("flip") else ""))
    pol = (info.get("br").policy.get((qa, qp)) if info.get("br") else None) or {}
    if pol:
        print(f"    BR         : {_top(pol, None if wide else 3)}"
              + (f"   argmax={best_move}" if best_move else ""))
    mine = info.get("dist") or {}
    if mine:
        print(f"    Our distribution: {_top(mine, None if wide else 4)}"
              + ("   (with difficulty/style/noise)" if len(mine) > 1 else ""))
    print(f"    Chosen     : {a}    opponent {b}" +
          ("" if gap is None else f"    step regret {gap:.4f}"))


def main() -> None:
    ap = argparse.ArgumentParser(description="Courage (勇气) - single-game decision trace")
    ap.add_argument("--style", default="strong", help="Opponent pattern (courage/bots/opponents.py)")
    ap.add_argument("--model", default="mix",
                    help="hand/type/context/hybrid/mix/mixnohand/uniform")
    ap.add_argument("--belief", default="hand", choices=["hand", "encoder"])
    ap.add_argument("--opening", default="off", choices=["safe", "off"])
    ap.add_argument("--start", default="1,1")
    ap.add_argument("--game", type=int, default=0, help="Which game to expand (0-based)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--cap", type=int, default=99)
    ap.add_argument("--max-rounds", dest="max_rounds", type=int, default=99,
                    help="Max rounds of detail to expand")
    ap.add_argument("--wide", action="store_true", help="Do not truncate; print all moves")
    ap.add_argument("--kappa", type=float, default=0.0,
                    help="Channel-disagreement pricing kappa (0=risk neutral)")
    ap.add_argument("--zoo-index", dest="zoo_index", type=int, default=-1,
                    help="When >=0, expand the N-th sampled **style** (same batch as bench --zoo)")
    ap.add_argument("--zoo-n", dest="zoo_n", type=int, default=12)
    ap.add_argument("--zoo-seed", dest="zoo_seed", type=int, default=1)
    ap.add_argument("--zoo-alpha", dest="zoo_alpha", type=float, default=1.0)
    ap.add_argument("--zoo-sharp", dest="zoo_sharp", type=float, default=2.0)
    ap.add_argument("--no-regret", dest="no_regret", action="store_true",
                    help="Skip exact oracle (faster, but no Q/regret)")
    args = ap.parse_args()

    if args.zoo_index < 0 and args.style not in OPPONENTS:
        raise SystemExit(f"Unknown opponent {args.style}; available: {sorted(OPPONENTS)}")
    start = tuple(int(x) for x in args.start.split(","))
    if len(start) != 2:
        raise SystemExit("--start needs two integers, e.g. 1,1")

    cfg = model_config(args.model, args.belief, args.opening, kappa=args.kappa)
    ai = build_player(cfg)
    if args.zoo_index >= 0:
        profs = sample_zoo(args.zoo_n, seed=args.zoo_seed, alpha=args.zoo_alpha,
                           sharpness=args.zoo_sharp)
        idx = min(max(args.zoo_index, 0), len(profs) - 1)
        spec = StyleOpponent(profs[idx], name=f"zoo{idx}")
    else:
        spec = OPPONENTS[args.style]
    opp = OpponentAgent(spec, random.Random(0))
    oracle = None if args.no_regret else oracle_for(spec)

    print(f"Model {args.model}  gate {cfg.gate}  "
          f"belief {cfg.belief_source}  opening {cfg.opening}")
    game_rng = random.Random(args.seed)
    for g in range(args.game + 1):
        gs = game_rng.randrange(1 << 30)
        verbose = (g == args.game)
        if not verbose:
            run_game(ai, opp, oracle, args.cap, start, gs, False, args.wide,
                     args.max_rounds)
            continue
        out = run_game(ai, opp, oracle, args.cap, start, gs, True, args.wide,
                       args.max_rounds)

    if oracle is not None:
        try:
            v = oracle.value(*_start_state(oracle, start))
            print(f"\nV*(start {start[0]},{start[1]}) = {v:+.4f}   "
                  f"(achievable value upper bound for this opponent)")
        except KeyError:
            pass
    print(f"Result {out['result']:+d}  rounds {out['rounds']}  "
          f"regret {out['regret']:.4f}  ({out['decisions']} decisions)")
    model = getattr(getattr(ai, "agent", ai), "type_model", None)
    if model is not None and hasattr(model, "summary"):
        print(f"Channel summary  {model.summary()}")


def _start_state(oracle: AugSolution, start: Tuple[int, int]):
    n = oracle.tables.needs
    return (start[0], start[1], 0, 0, 0 if "t" in n else 0)


if __name__ == "__main__":
    main()
