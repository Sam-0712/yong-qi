"""Generate a large-scale mixed-game corpus (for the "learned opponent model").

Not just random games: pure random only covers legality and learns no style structure.
Here we mix by distribution:
  - uniform random legal moves (covers boundaries/endgames)
  - 7 scripted bots
  - fixed-pattern generators: defensive, dispersed small-attack pressure, low-qi alternation
  - fixed routines: 4-play, 2-play, rational converter
and support a random starting qi (endgames).

Usage:
  python -m tools.gen_corpus --games 1000 --out data/corpus/pilot.jsonl
  python -m tools.gen_corpus --games 20000 --out data/corpus/corpus_v1.jsonl

Output JSONL: one record per game, containing both sides' policy names, starting qi,
the full sequence, result, number of rounds and seed.
Consumers can take samples from either the p1 or the p2 perspective; train/val/test are
split by policy name to avoid same-distribution leakage.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter
from typing import Dict

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from courage.bots.opponents import OPPONENTS, make_opponent
from courage.bots.style_profiles import (StyleOpponentAgent, sample_zoo,
                                         style_spec_name)
from courage.core.rules import judge, next_qi


def make_agent(name: str, seed: int):
    """Opponent scripts all come from courage/bots/opponents.py.

    Shares the same definitions with `learning/type_model.py` (the scripts assumed by the
    type posterior) and `tools/bench.py` (the scripts the evaluation actually runs) — before
    this the three each had their own copy and had already diverged.
    """
    return make_opponent(name, seed)


POLICIES: Dict[str, float] = {
    "random": 0.15,
    "turtle": 0.07,
    "defensive": 0.10,
    "aggressive": 0.07,
    "cycler": 0.05,
    "anti_jump": 0.05,
    "mirror": 0.05,
    "pressure": 0.12,
    "alternate_low": 0.12,
    "exploit4": 0.07,
    "two": 0.08,
    "converter": 0.07,
}

_MISSING = [k for k in POLICIES if k not in OPPONENTS]
if _MISSING:
    raise RuntimeError(f"Corpus strategy not defined in courage/bots/opponents.py: {_MISSING}")


def choose_policy(rng: random.Random) -> str:
    r = rng.random() * sum(POLICIES.values())
    acc = 0.0
    last = "random"
    for name, w in POLICIES.items():
        last = name
        acc += w
        if r <= acc:
            return name
    return last


class StyleAgent(StyleOpponentAgent):
    """Match-play object for a style opponent; `reset` is a no-op (styles are stateless)."""

    def reset(self) -> None:
        pass


def _make_style_agents(profiles, k1: int, k2: int, seed: int, tag: int):
    """Each side takes an **independent** style from the pool (the same profile would make
    "our history ↔ opponent move" show a spurious correlation that does not exist in the
    corpus and does not hold at deployment).

    The name carries a pool-seed prefix so it does not get confused with ``zoo0..N`` from
    ``tools/bench --zoo`` — the style seeds of the evaluation set and of the training set
    must be distinguishable.
    """
    n = len(profiles)
    a1 = StyleAgent(profiles[k1 % n], random.Random(seed * 2 + 1))
    a2 = StyleAgent(profiles[k2 % n], random.Random(seed * 2 + 2))
    return f"style{tag}-{k1 % n}", f"style{tag}-{k2 % n}", a1, a2


def play_one(game: int, args) -> dict:
    seed = (args.seed * 2_654_435_761 + game * 97 + 12_345) & 0x7FFFFFFF
    rng = random.Random(seed)
    # Style games draw from a separate RNG: with style_frac=0 the rng stream stays bit-identical to the old corpus.
    style_rng = random.Random(seed ^ 0x5EED_5EED)
    if args.style_frac > 0 and style_rng.random() < args.style_frac:
        n1, n2, a1, a2 = _make_style_agents(
            args._styles, style_rng.randrange(len(args._styles)),
            style_rng.randrange(len(args._styles)), seed, args.style_seed)
    else:
        n1, n2 = choose_policy(rng), choose_policy(rng)
        a1 = make_agent(n1, seed * 2 + 1)
        a2 = make_agent(n2, seed * 2 + 2)
    a1.reset(); a2.reset()

    if rng.random() < args.random_start_frac:
        qa, qp = rng.randint(0, 5), rng.randint(0, 5)
    else:
        qa = qp = 3

    own, opp, qis = [], [], []
    result, rounds = 0, args.steps
    for r in range(1, args.steps + 1):
        x = a1.act(qa, qp)
        y = a2.act(qp, qa)
        own.append(x); opp.append(y); qis.append([qa, qp])
        w = judge(x, y)
        a1.observe(qa, qp, x, y)
        a2.observe(qp, qa, y, x)
        if w != 0:
            result, rounds = w, r
            break
        qa, qp = next_qi(qa, x), next_qi(qp, y)
    return {"game": game, "seed": seed, "mode": args.mode,
            "p1": n1, "p2": n2, "start": [qis[0][0], qis[0][1]] if qis else [3, 3],
            "result": result, "rounds": rounds,
            "own_seq": own, "opp_seq": opp, "qi_seq": qis}


def main() -> None:
    ap = argparse.ArgumentParser(description="Courage (勇气) - mixed-play corpus generation")
    ap.add_argument("--games", type=int, default=20000)
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--mode", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--random-start-frac", dest="random_start_frac",
                    type=float, default=0.3, help="Fraction of random starting qi (endgames)")
    ap.add_argument("--style-frac", dest="style_frac", type=float, default=0.0,
                    help="Fraction of style games; styles come from sample_zoo (parameterized tendencies, no script)")
    ap.add_argument("--style-pool", dest="style_pool", type=int, default=256,
                    help="Style pool size (one profile sampled per game)")
    ap.add_argument("--style-seed", dest="style_seed", type=int, default=900001,
                    help="Style-pool seed; must avoid the seed used by bench --zoo")
    ap.add_argument("--style-alpha", dest="style_alpha", type=float, default=1.0)
    ap.add_argument("--style-sharp", dest="style_sharp", type=float, default=2.0)
    ap.add_argument("--out", default="data/corpus/corpus_v1.jsonl")
    args = ap.parse_args()
    args._styles = (sample_zoo(args.style_pool, seed=args.style_seed,
                               alpha=args.style_alpha,
                               sharpness=args.style_sharp)
                    if args.style_frac > 0 else [])
    if args._styles and args.style_seed == 1:
        raise SystemExit("--style-seed=1 overlaps the default tools/bench --zoo seed; choose another")

    out = args.out if os.path.isabs(args.out) else os.path.join(_ROOT, args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    stats = Counter()
    total_steps = 0
    with open(out, "w", encoding="utf-8") as f:
        for g in range(args.games):
            rec = play_one(g, args)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            stats[(rec["p1"], rec["p2"])] += 1
            total_steps += len(rec["own_seq"])
            if (g + 1) % 1000 == 0:
                print(f"  {g+1}/{args.games} games, {total_steps} steps")
    print(f"written {out}")
    print(f"games={args.games} steps={total_steps} avg_steps={total_steps/args.games:.1f}")
    print("top pairings:", stats.most_common(8))
    if args._styles:
        print(f"style games={sum(v for (a, b), v in stats.items() if a.startswith('style'))}"
              f" pool={len(args._styles)} seed={args.style_seed}")


if __name__ == "__main__":
    main()
