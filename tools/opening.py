"""item 3: information-gain opening move.

Treat "opponent type" as a latent variable (here we use the set of scripted bots).
For a candidate opening move a, compute the mutual information I(type; response | a)
it yields about the type. For **memory-based** opponents (mirror/anti_jump), a
changes their response, hence positive information gain; for memoryless opponents
I=0. Pick the a with maximum I as the opening move, then switch to belief-based
BR exploitation.

Usage: python -m tools.opening
"""

from __future__ import annotations

import argparse
import math
import os
import random
import statistics
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from courage.agents import BotAgent, OnlineBRAgent, run_duel
from courage.bots.scripts import bots_by_name
from courage.core.rules import get_valid_moves
from courage.solvers.best_response import solve_best_response
from courage.solvers.equilibrium import build_tables
from courage.policy.settings import PlaySettings


def _entropy(ps):
    return -sum(p * math.log(p + 1e-12) for p in ps if p > 0)


def info_gain_table(mode=0):
    types = list(bots_by_name)
    qi = 3
    cands = get_valid_moves(qi, mode=mode)
    rows = {}
    Ht = math.log(len(types))  # uniform prior entropy
    for a in cands:
        # P(type, response | a)
        joint = {}
        for t in types:
            dist = bots_by_name[t].policy(qi, qi, mode=mode, last_opp=a)  # opponent has 3 qi, we have 3 qi
            for b, p in dist.items():
                joint[(t, b)] = joint.get((t, b), 0.0) + p / len(types)
        # P(response)
        Pb = {}
        for (t, b), v in joint.items():
            Pb[b] = Pb.get(b, 0.0) + v
        # H(type | b)
        cond = 0.0
        for b, pb in Pb.items():
            sub = [v for (t, bb), v in joint.items() if bb == b]
            s = sum(sub) or 1.0
            cond += pb * _entropy([x / s for x in sub])
        rows[a] = max(0.0, Ht - cond)
    return rows


class OpeningAgent:
    def __init__(self, base, first_move):
        self.base = base
        self.first = first_move
        self.t = 0

    def act(self, own, opp):
        if self.t == 0:
            self.t += 1
            # if the opening move is illegal, fall back to base
            if self.first in get_valid_moves(own, mode=self.base.mode):
                return self.first
        self.t += 1
        return self.base.act(own, opp)

    def observe(self, *a):
        self.base.observe(*a)

    def reset(self):
        self.t = 0
        self.base.reset()


def br_first_move(mode=0):
    types = list(bots_by_name)
    opp = {}
    for qa in range(6):
        for qp in range(6):
            d = {}
            for t in types:
                for b, p in bots_by_name[t].policy(qp, qa, mode=mode, last_opp=None).items():
                    d[b] = d.get(b, 0.0) + p / len(types)
            opp[(qa, qp)] = d
    T = build_tables(mode)
    br = solve_best_response(mode, opp, gamma=0.95, max_sweeps=1500, tol=1e-6, tables=T)
    pol = br.policy.get((3, 3), {})
    return max(pol.items(), key=lambda kv: kv[1])[0] if pol else "防御"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=10)
    ap.add_argument("--cap", type=int, default=99,
                    help="Fallback round cap (not a product settlement limit)")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    table = info_gain_table(0)
    print("First-move information gain I(type;response|a):")
    for a, ig in sorted(table.items(), key=lambda kv: -kv[1]):
        print(f"  {a:<8} {ig:.4f} nats")
    a_info = max(table.items(), key=lambda kv: kv[1])[0]
    a_br = br_first_move(0)
    print(f"\nInformation-gain first move = {a_info}   Belief-BR first move = {a_br}")

    opps = ["mirror", "anti_jump", "aggressive", "defensive"]
    print(f"\n{'Opponent':<12}{'info first':>22}{'BR first':>22}{'random first':>22}")
    for name in opps:
        row = []
        for first in (a_info, a_br, "跳"):
            base = OnlineBRAgent(PlaySettings(), mode=0, br_sweeps=150)
            ai = OpeningAgent(base, first)
            r = run_duel(ai, BotAgent(bots_by_name[name]), mode=0,
                         games=args.games, cap=args.cap, seed=args.seed)
            row.append(f"{r['wins']/r['games']:>10.0%}/{statistics.mean(r['rounds']):>4.1f}r")
        print(f"{name:<12}" + "".join(f"{c:>22}" for c in row))


if __name__ == "__main__":
    main()
