"""Opening book construction and verification (Monte Carlo tuning of the opening-move distribution).

Usage:
    python -m tools.opening_mc build --games 30 --save          # train and save
    python -m tools.opening_mc show                             # inspect the distribution
    python -m tools.opening_mc check --depth 3                  # exhaustive check against scripted patterns

Idea (carried over from 3.0): run a large number of rounds of simulation for each opening move,
use the **win rate** to decide its share, then smooth/temperature it into a probability
distribution → sample. Benefits: the opening move is random (cannot be scripted against),
every move is possible, and good moves take the majority.
"""

from __future__ import annotations

import argparse
import itertools
import random
import statistics
import sys
from typing import Callable, Dict, List, Optional

from courage.agents import BotAgent, OnlineBRAgent, ScriptedAgent, run_duel
from courage.bots.scripts import bots_by_name, sample_policy, MOVES_ATTR
from courage.core.rules import get_valid_moves, judge, next_qi
from courage.policy.opening import (OpeningBook, build_style_book,
                                   scores_to_probs, DEFAULT_BOOK_NAME)
from courage.storage.artifacts import save_json, load_json

QI0 = 3


# ── Scripted opponents: cover "the patterns a human would use" ──
def _max_atk(own: int) -> str:
    legal = get_valid_moves(own)
    atk = [m for m in legal if MOVES_ATTR[m][1] > 0]
    return max(atk, key=lambda m: MOVES_ATTR[m][1]) if atk else "吐气"


def f_patient(own, opp, t):          # exhale type: save up to 5 qi, then one strike
    if own >= 5:
        return "咏春"
    if own >= 4 and opp <= 3:
        return "螺旋环"
    return "吐气"


def f_guard_then_build(own, opp, t):  # defend once first, then build qi (the pattern discovered this time)
    if t == 0:
        return "防御"
    return f_patient(own, opp, t)


def f_rusher(own, opp, t):
    return _max_atk(own)


def f_punish_low(own, opp, t):        # press as soon as the opponent's qi is low
    if opp <= 1 and own >= 3:
        return _max_atk(own)
    return f_patient(own, opp, t)


SCRIPTED = {
    "patient": f_patient,
    "guard_build": f_guard_then_build,
    "rusher": f_rusher,
    "punish_low": f_punish_low,
}


def opponent_pool(mode: int) -> Dict[str, object]:
    pool: Dict[str, object] = {}
    for name in ["turtle", "aggressive", "defensive", "random", "cycler", "mirror", "anti_jump"]:
        pool[name] = BotAgent(bots_by_name[name], mode=mode)
    for name, fn in SCRIPTED.items():
        pool[name] = ScriptedAgent(fn)
    return pool


def make_ai(mode: int,
            style: str = "balanced", sweeps: int = 600) -> OnlineBRAgent:
    """AI used for MC evaluation: the continuation policy carries the target style, so that
    "what this move is worth against this style" is the true value."""
    from courage.policy.settings import PlaySettings
    return OnlineBRAgent(mode=mode,
                         settings=PlaySettings(1.0, style), br_sweeps=sweeps,
                         rng=random.Random(0))


def play_forced(ai, opp, first: str, cap: int = 99):
    """Force the AI's opening move to be first; everything else follows the production policy.
    Returns (result, rounds)."""
    ai.reset()
    opp.reset()
    qa = qp = QI0
    forced = first
    for r in range(1, cap + 1):
        a = forced if forced is not None else ai.act(qa, qp)
        forced = None
        b = opp.act(qp, qa)
        w = judge(a, b)
        ai.observe(qa, qp, a, b)
        opp.observe(qp, qa, b, a)
        if w != 0:
            return w, r
        qa, qp = next_qi(qa, a), next_qi(qp, b)
    return 0, cap


STYLES = ["balanced", "aggressive", "defensive", "gambler", "thinker"]


def build(args):
    """With style=all returns {style: OpeningBook}, otherwise returns a single OpeningBook."""
    mode = args.mode
    styles = STYLES if args.style == "all" else [args.style]
    books = {}
    for style in styles:
        books[style] = build_one(args, mode, style)
        print()
    if len(books) == 1:
        return next(iter(books.values()))
    print("=== Five-style opening book comparison (first-move share %) ===")
    print("First move " + "".join(f"{s:>12}" for s in styles))
    for m in get_valid_moves(QI0, mode=mode):
        row = f"{m:<6} " + "".join(f"{books[s].probs.get(m,0)*100:11.1f}%" for s in styles)
        print(row)
    return books


def build_one(args, mode: int, style: str) -> OpeningBook:
    pool = opponent_pool(mode)
    moves = get_valid_moves(QI0, mode=mode)
    print(f"=== Style: {style} ===")
    scores: Dict[str, float] = {}
    detail: Dict[str, float] = {}
    print(f"First-move candidates: {moves}")
    print(f"{'First':<6}{'Score':>8}{'W':>6}{'D':>6}{'L':>6}   by opponent")
    for m in moves:
        w = d = l = 0
        per: List[str] = []
        for oname, opp in pool.items():
            ow = od = ol = 0
            ai = make_ai(mode, style, args.sweeps)
            for _ in range(args.games):
                res, _r = play_forced(ai, opp, m, args.cap)
                if res == 1:
                    ow += 1
                elif res == -1:
                    ol += 1
                else:
                    od += 1
            n = max(1, ow + od + ol)
            sw = (ow + 0.5 * od) / n
            per.append(f"{oname}:{sw:.2f}")
            w, d, l = w + ow, d + od, l + ol
        n = max(1, w + d + l)
        scores[m] = (w + 0.5 * d) / n
        detail[m] = scores[m]
        print(f"{m:<6}{scores[m]:>8.3f}{w:>6}{d:>6}{l:>6}   {' '.join(per)}")

    # score (from large-sample games) × style prior → opening-move distribution for that style
    book = build_style_book(scores, style, args.temp, args.eps)
    book.meta.update({
        "mode": mode, "style": style, "games_per_opp": args.games, "cap": args.cap,
    })
    print("\nFirst-move distribution:")
    for m, p in sorted(book.probs.items(), key=lambda kv: -kv[1]):
        print(f"  {m:<5}{p*100:5.1f}%   (bar {'█' * int(round(p * 40))})")
    return book


# ── Exhaustive pattern check: can a human reliably beat the AI with a fixed ≤N-move script ──
def check(args) -> None:
    mode = args.mode
    book = None
    if args.book:
        blob = load_json(args.book)
        book = OpeningBook.from_dict(blob) if blob else None

    lines = list(itertools.product(
        ["吐气", "馒头", "双馒", "雷切", "防御", "跳"], repeat=args.depth))
    wins = 0
    examples: List[str] = []
    for seq in lines:
        ai = make_ai(mode)
        if book is not None:
            ai.opening_book = book
        ai.reset()
        qa = qp = QI0
        human = list(seq)
        played = []
        for r in range(1, args.cap + 1):
            a = ai.act(qa, qp)
            if human:
                b = human.pop(0)
                if b not in get_valid_moves(qp, mode=mode):
                    b = "吐气"
            else:
                b = "咏春" if qp >= 5 else "吐气"
            played.append(f"{a}/{b}")
            w = judge(a, b)
            ai.observe(qa, qp, a, b)
            if w != 0:
                if w == -1:
                    wins += 1
                    if len(examples) < 3:
                        examples.append(" ".join(played))
                break
            qa, qp = next_qi(qa, a), next_qi(qp, b)
    tot = len(lines)
    print(f"Fixed-script enumeration: depth {args.depth}, {tot} scripts, human wins {wins} "
          f"({wins / tot * 100:.1f}%)")
    for e in examples:
        print("   e.g.:", e)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--mode", type=int, default=0)
        p.add_argument("--cap", type=int, default=99,
                       help="Fallback round cap (not a product settlement limit)")

    b = sub.add_parser("build")
    b.add_argument("--games", type=int, default=30, help="Games per opponent per first move")
    b.add_argument("--temp", type=float, default=0.12)
    b.add_argument("--eps", type=float, default=0.04)
    b.add_argument("--style", default="balanced",
                   choices=STYLES + ["all"], help="Style (all = one book per style)")
    b.add_argument("--sweeps", type=int, default=250, help="BR sweeps during MC continuation")
    b.add_argument("--save", action="store_true")
    b.add_argument("--out", default="")
    common(b)
    b.set_defaults(func=lambda a: _do_build(a))

    s = sub.add_parser("show")
    s.add_argument("--book", default=DEFAULT_BOOK_NAME)
    s.set_defaults(func=lambda a: _do_show(a))

    c = sub.add_parser("check")
    c.add_argument("--depth", type=int, default=3)
    c.add_argument("--book", default="")
    common(c)
    c.set_defaults(func=check)

    args = ap.parse_args()
    args.func(args)


def _do_build(args) -> None:
    result = build(args)
    if not args.save:
        return
    if isinstance(result, dict):
        for st, b in result.items():
            name = f"opening_mode{args.mode}_{st}.json"
            save_json(name, b.to_dict())
            print(f"Saved: data/artifacts/{name}")
    else:
        name = args.out or f"opening_mode{args.mode}_{args.style}.json"
        save_json(name, result.to_dict())
        print(f"\nSaved: data/artifacts/{name}")


def _do_show(args) -> None:
    blob = load_json(args.book)
    if not blob:
        print(f"Not found: {args.book}; run build --save first")
        return
    book = OpeningBook.from_dict(blob)
    print("meta:", {k: v for k, v in book.meta.items() if k != "scores"})
    for m, p in sorted(book.probs.items(), key=lambda kv: -kv[1]):
        print(f"  {m:<5}{p*100:5.1f}%")


if __name__ == "__main__":
    main()
