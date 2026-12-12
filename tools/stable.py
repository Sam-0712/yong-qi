"""Stability benchmark: turn "nothing goes wrong" into a reproducible PASS/FAIL table.

"Stable" is not "stronger". It asks five questions, each of which can be measured:

1. **No deadlock**: 13 patterns × 4 starting qi values × N games — are there games that run to
   ``cap=99``? Target 0 timeouts; also report mean/max rounds, because "almost timing out" is a bad
   smell too.
2. **Decision latency**: the actual latency p50/p95/p99/max of each ``act()`` step, plus the total per
   game. Budget line ``p99 < 30ms`` (a 10-move game is only 300ms, imperceptible to the player).
3. **Determinism**: run the same seed twice, the per-game move sequence must be bit-identical;
   different seeds must differ (otherwise the seed never entered the decision stream at all).
4. **No crash**: walk all 36 states (``core/state.iter_states``), plus random states + random history;
   check for exceptions, illegal moves, and whether the distribution is normalized/finite. A broken
   distribution does not raise — it only makes BR take the argmax over wrong numbers — so it must be
   checked explicitly.
5. **Degeneracy**: in how many games does a single move take >95% of the moves (= only one move), or
   does the same move repeat >6 times in a row (= stuck in a local loop)? Target 0. Only games with
   ≥4 rounds are counted, since short games are naturally "all the same move".

The other two are the **risk verifications** called out in the task, not invented metrics:

6. **Convergence**: ``solve_best_response`` / ``solve_channel_br`` return silently when ``tol`` is not
   satisfied; ``meta["sweeps"] == max_sweeps`` is the signal. Count how often the cap is hit.
7. **Cycle breaking**: the trigger rate of ``anti_loop``'s history-cycle detection, and whether the
   **state actually advanced** after the trigger (did (qa,qp) change after that round). Triggering
   without advancing = a wasted deviation from BR.

Usage
-----
    python -m tools.stable                        # default package (≈40s)
    python -m tools.stable --preset sharp         # switch preset
    python -m tools.stable --full                 # extended version (≈4min)
    python -m tools.stable --json data/experiments/stable_report.json
    python -m tools.stable --compare              # preset acceptance: compare against bench's exact oracle

``--compare`` is the acceptance line from the task: 13 patterns + 8 sampled styles, ≥30 games each,
run once for (1,1) and once for (3,3), with the **current default config** as the reference; requires
timeouts=0, p99<30ms, win rate not below the default, and regret not above the default +10%.

Exit code: 1 when any FAIL exists (can be wired straight into CI / used as a watchdog for manual runs).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import random
import statistics
import sys
import time
import unicodedata
from typing import Dict, List, Optional, Sequence, Tuple

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from courage.bots.opponents import OPPONENTS, OpponentAgent, names
from courage.core.rules import get_valid_moves, judge, next_qi
from courage.core.state import iter_states
from courage.pipeline import PlayerConfig, build_player
from courage.presets import preset

CAP = 99
STARTS: List[Tuple[int, int]] = [(0, 0), (1, 1), (3, 3), (5, 5)]
P99_BUDGET_MS = 30.0          # decision-latency budget line
DEGEN_SHARE = 0.95            # single-move share red line
DEGEN_RUN = 6                 # same-move-in-a-row red line
DEGEN_MIN_ROUNDS = 4          # games that are too short are not counted for degeneracy
LOOP_ADVANCE_MIN = 0.80       # required share of cycle breaks that actually advance


# ── Utilities ──

def _seed(agent, seed: int) -> None:
    """Pin down one game's random stream (works for wrapper objects like CouragePlayer)."""
    target = getattr(agent, "agent", agent)
    if hasattr(target, "rng"):
        target.rng = random.Random(seed)


def _pct(xs: Sequence[float], p: float) -> float:
    """Linearly interpolated quantile (xs must already be sorted; an empty list returns 0)."""
    if not xs:
        return 0.0
    if len(xs) == 1:
        return float(xs[0])
    k = (len(xs) - 1) * min(max(p, 0.0), 1.0)
    lo, hi = int(math.floor(k)), int(math.ceil(k))
    return float(xs[lo] + (xs[hi] - xs[lo]) * (k - lo))


def _w(s: str) -> int:
    """Display width (CJK counts as 2)."""
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in str(s))


def _mode_of(agent) -> int:
    """Get an agent's rule mode (CouragePlayer wraps one layer; a bare agent also has mode)."""
    cfg = getattr(agent, "cfg", None)
    return int(getattr(cfg, "mode", getattr(agent, "mode", 0)))


def _sk(start: Tuple[int, int]) -> str:
    """Stable key for a starting qi pair (JSON cannot use tuples as keys)."""
    return f"{start[0]},{start[1]}"


def _pad(s, n: int, align: str = "left") -> str:
    s = str(s)
    gap = max(0, n - _w(s))
    return (" " * gap + s) if align == "right" else (s + " " * gap)


# ── Single game ──

def _dist_health(dist: Optional[Dict[str, float]], legal: Sequence[str]) -> bool:
    """Whether the distribution is usable: non-empty, keys legal, values finite and non-negative,
    normalized."""
    if not dist:
        return False
    total = 0.0
    for m, v in dist.items():
        if m not in legal:
            return False
        try:
            fv = float(v)
        except (TypeError, ValueError):
            return False
        if not math.isfinite(fv) or fv < -1e-12:
            return False
        total += fv
    return abs(total - 1.0) <= 1e-6


def play_game(ai, opp, start: Tuple[int, int] = (3, 3), cap: int = CAP,
              seed: int = 0) -> dict:
    """One game: same semantics as ``agents.run_duel``, plus latency / cycle-break /
    distribution-health recording."""
    inner = getattr(ai, "agent", ai)
    _seed(ai, seed * 2 + 1)
    _seed(opp, seed * 2 + 2)
    ai.reset()
    opp.reset()

    qa, qp = start
    seq: List[str] = []
    opp_seq: List[str] = []
    times: List[float] = []
    sweeps: List[int] = []
    loop_flags: List[bool] = []
    advanced: List[bool] = []
    bad_dist = 0
    result, rounds = 0, cap

    for rnd in range(1, cap + 1):
        legal = get_valid_moves(qa, mode=_mode_of(ai))
        before = (qa, qp)
        t0 = time.perf_counter()
        a = ai.act(qa, qp)
        times.append((time.perf_counter() - t0) * 1000.0)
        info = getattr(inner, "last_info", None) or {}
        b = opp.act(qp, qa)

        if a not in legal or not _dist_health(info.get("dist"), legal):
            bad_dist += 1
        br = info.get("br")
        if br is not None:
            try:
                sweeps.append(int(br.meta.get("sweeps", 0)))
            except (AttributeError, TypeError, ValueError):
                pass
        hit_loop = bool(info.get("loop_break"))
        loop_flags.append(hit_loop)

        seq.append(a)
        opp_seq.append(b)
        w = judge(a, b)
        ai.observe(qa, qp, a, b)
        opp.observe(qp, qa, b, a)
        if hit_loop:
            advanced.append((next_qi(qa, a), next_qi(qp, b)) != before)
        if w != 0:
            result, rounds = w, rnd
            break
        qa, qp = next_qi(qa, a), next_qi(qp, b)

    return {"result": result, "rounds": rounds, "seq": seq, "opp_seq": opp_seq,
            "times": times, "sweeps": sweeps, "loop": loop_flags,
            "advanced": advanced, "bad_dist": bad_dist}


def degeneracy(seq: Sequence[str], min_rounds: int = DEGEN_MIN_ROUNDS
               ) -> Optional[Tuple[float, int]]:
    """(highest single-move share, longest run of the same move); returns None if the game is too
    short (excluded from the statistics)."""
    if len(seq) < min_rounds:
        return None
    counts: Dict[str, int] = {}
    for m in seq:
        counts[m] = counts.get(m, 0) + 1
    share = max(counts.values()) / len(seq)
    best = cur = 0
    prev = None
    for m in seq:
        cur = cur + 1 if m == prev else 1
        prev = m
        best = max(best, cur)
    return share, best


# ── Dimensions ──

def check_liveness(cfg: PlayerConfig, opp_names: Sequence[str],
                   starts: Sequence[Tuple[int, int]], games: int,
                   cap: int = CAP, seed: int = 1) -> dict:
    """All patterns × starting qi × games: timeouts, rounds, per-decision latency, degeneracy,
    convergence, cycle breaking."""
    ai = build_player(cfg)
    per_start: Dict[str, dict] = {}
    times: List[float] = []
    sweeps: List[int] = []
    loop_n = adv_n = dec_n = 0
    mixed_games = share_bad = run_bad = bad_dist = 0
    game_ms: List[float] = []
    by_opp: Dict[str, dict] = {}

    for start in starts:
        rng = random.Random(seed + start[0] * 131 + start[1] * 17)
        row = {"games": 0, "timeouts": 0, "wins": 0, "losses": 0,
               "rounds": [], "max_rounds": 0}
        for name in opp_names:
            opp = OpponentAgent(OPPONENTS[name], random.Random(0))
            acc = by_opp.setdefault(name, {"games": 0, "timeouts": 0, "wins": 0,
                                           "rounds": 0})
            for _ in range(games):
                gs = rng.randrange(1 << 30)
                g = play_game(ai, opp, start, cap, gs)
                row["games"] += 1
                row["rounds"].append(g["rounds"])
                row["max_rounds"] = max(row["max_rounds"], g["rounds"])
                if g["result"] == 0:
                    row["timeouts"] += 1
                    acc["timeouts"] += 1
                elif g["result"] == 1:
                    row["wins"] += 1
                    acc["wins"] += 1
                else:
                    row["losses"] += 1
                acc["games"] += 1
                acc["rounds"] += g["rounds"]

                times.extend(g["times"])
                game_ms.append(sum(g["times"]))
                sweeps.extend(g["sweeps"])
                bad_dist += g["bad_dist"]
                dec_n += len(g["seq"])
                hits = sum(1 for f in g["loop"] if f)
                loop_n += hits
                adv_n += sum(1 for f in g["advanced"] if f)

                dg = degeneracy(g["seq"])
                if dg is not None:
                    mixed_games += 1
                    if dg[0] > DEGEN_SHARE:
                        share_bad += 1
                    if dg[1] > DEGEN_RUN:
                        run_bad += 1
        row["mean_rounds"] = statistics.mean(row.pop("rounds")) if row["games"] else 0.0
        per_start[_sk(start)] = row

    times.sort()
    sweeps.sort()
    game_ms.sort()
    capped = sum(1 for s in sweeps if s >= cfg.br_sweeps) if sweeps else 0
    total_to = sum(r["timeouts"] for r in per_start.values())
    return {
        "per_start": per_start,
        "by_opp": by_opp,
        "games": sum(r["games"] for r in per_start.values()),
        "timeouts": total_to,
        "wins": sum(r["wins"] for r in per_start.values()),
        "losses": sum(r["losses"] for r in per_start.values()),
        "mean_rounds": statistics.mean([r["mean_rounds"] for r in per_start.values()]),
        "max_rounds": max(r["max_rounds"] for r in per_start.values()),
        "decisions": dec_n,
        "lat": {"n": len(times), "p50": _pct(times, .50), "p95": _pct(times, .95),
                "p99": _pct(times, .99), "max": times[-1] if times else 0.0,
                "mean": statistics.mean(times) if times else 0.0},
        "game_ms": {"p50": _pct(game_ms, .50), "p95": _pct(game_ms, .95),
                    "max": game_ms[-1] if game_ms else 0.0},
        "sweeps": {"n": len(sweeps), "p50": _pct(sweeps, .50),
                   "p99": _pct(sweeps, .99),
                   "max": sweeps[-1] if sweeps else 0, "capped": capped},
        "loop": {"n": loop_n, "rate": loop_n / dec_n if dec_n else 0.0,
                 "advanced": adv_n,
                 "advance_rate": adv_n / loop_n if loop_n else 0.0},
        "degen": {"games": mixed_games, "share_bad": share_bad, "run_bad": run_bad},
        "bad_dist": bad_dist,
    }


def check_cold(cfg: PlayerConfig) -> dict:
    """Cold start: the latency of constructing the player + the first decision (opening-book path, no BR)."""
    t0 = time.perf_counter()
    ai = build_player(cfg)
    build_ms = (time.perf_counter() - t0) * 1000.0
    start = (0, 0) if cfg.mode == 1 else (3, 3)
    t0 = time.perf_counter()
    mv = ai.act(*start)
    cold_ms = (time.perf_counter() - t0) * 1000.0
    return {"build_ms": build_ms, "first_act_ms": cold_ms, "move": mv}


def check_determinism(cfg: PlayerConfig, opp_names: Sequence[str], games: int,
                      start: Tuple[int, int], seed: int) -> dict:
    """The same seed twice must match game by game; a different seed must not be identical."""
    def run(sd: int):
        ai = build_player(cfg)
        rows = []
        rng = random.Random(sd)
        for name in opp_names:
            opp = OpponentAgent(OPPONENTS[name], random.Random(0))
            for _ in range(games):
                gs = rng.randrange(1 << 30)
                g = play_game(ai, opp, start, CAP, gs)
                rows.append((name, gs, tuple(g["seq"]), tuple(g["opp_seq"]),
                             g["rounds"], g["result"]))
        return rows

    a, b = run(seed), run(seed)
    same = a == b
    diff_games = sum(1 for x, y in zip(a, b) if x[2] != y[2])
    c = run(seed + 1)
    changed = sum(1 for x, y in zip(a, c) if x[2] != y[2])
    return {"games": len(a), "identical": same,
            "diff_games_same_seed": diff_games,
            "diff_games_other_seed": changed,
            "distinct_seeds_ok": changed > 0}


def check_coverage(cfg: PlayerConfig, trials: int = 24, seed: int = 5) -> dict:
    """Full enumeration of the 36 states (fresh player / player with history) + random states +
    random history; mode=0 and mode=1 smoke tests."""
    problems: List[str] = []

    def probe(ai, qa: int, qp: int, tag: str, mode: int) -> None:
        legal = get_valid_moves(qa, mode=mode)
        try:
            mv = ai.act(qa, qp)
        except Exception as exc:                        # noqa: BLE001 — that is exactly what we want to catch
            problems.append(f"{tag} ({qa},{qp}) raised {type(exc).__name__}: {exc}")
            return
        if mv not in legal:
            problems.append(f"{tag} ({qa},{qp}) illegal move {mv}; legal={legal}")
        info = getattr(getattr(ai, "agent", ai), "last_info", None) or {}
        if not _dist_health(info.get("dist"), legal):
            problems.append(f"{tag} ({qa},{qp}) unhealthy distribution {info.get('dist')}")

    # (a) a fresh player for every state (steps=0, covers the opening-book branch)
    states = [(s.qa, s.qp) for s in iter_states(mode=cfg.mode)]
    for qa, qp in states:
        probe(build_player(cfg), qa, qp, "fresh", cfg.mode)

    # (b) one player with history walks all 36 states (covers the BR / mixture-channel branch)
    rng = random.Random(seed)
    trained = build_player(cfg)
    for _ in range(8):
        mv = rng.choice(get_valid_moves(3, mode=cfg.mode))
        omv = rng.choice(get_valid_moves(3, mode=cfg.mode))
        trained.observe(3, 3, mv, omv)
    for qa, qp in states:
        probe(trained, qa, qp, "trained", cfg.mode)

    # (c) random states + histories of random length (including 0 qi, full qi, one-sided high/low qi)
    for i in range(trials):
        qa, qp = rng.randrange(6), rng.randrange(6)
        p = build_player(cfg)
        for _ in range(rng.randrange(0, 10)):
            mv = rng.choice(get_valid_moves(rng.randrange(6), mode=cfg.mode))
            omv = rng.choice(get_valid_moves(rng.randrange(6), mode=cfg.mode))
            p.observe(qa, qp, mv, omv)
        probe(p, qa, qp, f"random{i}", cfg.mode)

    # (d) mode=1 smoke test: a different legal set (has an extra 无气拨), must not crash
    other = 1 - cfg.mode if cfg.mode in (0, 1) else 1
    smoke = 0
    for qa, qp in ((s.qa, s.qp) for s in iter_states(mode=other)):
        probe(build_player(dataclasses.replace(cfg, mode=other)), qa, qp,
              f"mode{other}", other)
        smoke += 1

    return {"states": len(states), "probes": len(states) * 2 + trials + smoke,
            "problems": problems, "smoke_mode": other, "smoke_states": smoke}


# ── Assemble the table ──

def run_suite(cfg: PlayerConfig, label: str = "stable",
              opp_names: Optional[Sequence[str]] = None,
              starts: Optional[Sequence[Tuple[int, int]]] = None,
              games: int = 12, det_games: int = 3, trials: int = 24,
              seed: int = 1) -> dict:
    """Run the whole suite and return ``{"rows": [...], "data": {...}}`` (rows already carry PASS/FAIL)."""
    opp_names = list(opp_names or names())
    starts = list(starts or STARTS)

    det_start = (3, 3) if (3, 3) in starts else starts[-1]
    live = check_liveness(cfg, opp_names, starts, games, CAP, seed)
    cold = check_cold(cfg)
    det = check_determinism(cfg, opp_names[:6], det_games, det_start, seed)
    cov = check_coverage(cfg, trials, seed + 4)

    rows: List[dict] = []

    def add(section: str, metric: str, actual: str, threshold: str, ok: bool) -> None:
        rows.append({"dim": section, "metric": metric, "actual": actual,
                     "threshold": threshold, "ok": bool(ok)})

    # 1. No deadlock
    for start in starts:
        r = live["per_start"][_sk(start)]
        add("No deadlock", f"{start[0]},{start[1]}",
            f"timeouts {r['timeouts']}/{r['games']}, avg {r['mean_rounds']:.1f} rounds,"
            f"max {r['max_rounds']}",
            "timeouts = 0", r["timeouts"] == 0)
    add("No deadlock", "Total",
        f"{live['games']} games, timeouts {live['timeouts']}, avg "
        f"{live['mean_rounds']:.1f}, max {live['max_rounds']} rounds",
        "timeouts = 0", live["timeouts"] == 0)

    # 2. Decision latency
    lat = live["lat"]
    add("Decision latency", f"act() × {lat['n']}",
        f"p50 {lat['p50']:.1f} / p95 {lat['p95']:.1f} / p99 {lat['p99']:.1f} / "
        f"max {lat['max']:.1f} ms",
        f"p99 < {P99_BUDGET_MS:.0f} ms", lat["p99"] < P99_BUDGET_MS)
    gm = live["game_ms"]
    add("Decision latency", "Total game time",
        f"p50 {gm['p50']:.0f} / p95 {gm['p95']:.0f} / max {gm['max']:.0f} ms",
        "Reference (no hard threshold)", True)
    add("Decision latency", "Cold start",
        f"build {cold['build_ms']:.1f} ms, first move {cold['first_act_ms']:.1f} ms",
        "first move < 50 ms", cold["first_act_ms"] < 50.0)

    # 3. Determinism
    add("Determinism", "same seed twice",
        f"{det['games']} games, moves {'identical' if det['identical'] else 'mismatched'}"
        f"({det['diff_games_same_seed']} mismatches)",
        "mismatch = 0", det["identical"])
    add("Determinism", "different seed",
        f"{det['diff_games_other_seed']}/{det['games']} games changed",
        "change >= 1 game", det["distinct_seeds_ok"])

    # 4. No crash
    first = f"; first issue: {cov['problems'][0]}" if cov["problems"] else ""
    add("No crash", "36-state full enumeration",
        f"{cov['probes']} calls (fresh player + history + random + mode{cov['smoke_mode']} smoke),"
        f"issues {len(cov['problems'])}{first}",
        "issues = 0", not cov["problems"])
    add("No crash", "Healthy distribution",
        f"illegal/unnormalized/NaN: {live['bad_dist']} of {live['decisions']} decisions",
        "bad distribution = 0", live["bad_dist"] == 0)

    # 5. Degeneracy
    dg = live["degen"]
    add("Degeneration", f"single-move share >{DEGEN_SHARE:.0%}",
        f"{dg['share_bad']}/{dg['games']} games",
        "= 0", dg["share_bad"] == 0)
    add("Degeneration", f"same-move streak >{DEGEN_RUN}",
        f"{dg['run_bad']}/{dg['games']} games",
        "= 0", dg["run_bad"] == 0)

    # 6. Convergence
    sw = live["sweeps"]
    add("Convergence", "Value iteration capped",
        f"capped {sw['capped']}/{sw['n']}, sweeps p50 {sw['p50']:.0f} / "
        f"p99 {sw['p99']:.0f} / max {sw['max']:.0f} (limit {cfg.br_sweeps})",
        "capped = 0", sw["capped"] == 0)

    # 7. Cycle breaking
    lp = live["loop"]
    add("Anti-loop", "Trigger rate",
        f"{lp['n']}/{live['decisions']} decisions ({lp['rate']:.1%})",
        "Reference (>50% means BR itself is looping)", lp["rate"] <= 0.5)
    add("Anti-loop", "Advance after trigger",
        f"{lp['advanced']}/{lp['n']} times ({lp['advance_rate']:.1%})",
        f"≥ {LOOP_ADVANCE_MIN:.0%}",
        lp["n"] == 0 or lp["advance_rate"] >= LOOP_ADVANCE_MIN)

    data = {"label": label, "config": dataclasses.asdict(cfg), "cold": cold,
            "liveness": live, "determinism": det, "coverage": cov,
            "thresholds": {"p99_ms": P99_BUDGET_MS, "degen_share": DEGEN_SHARE,
                           "degen_run": DEGEN_RUN, "loop_advance": LOOP_ADVANCE_MIN,
                           "cap": CAP}}
    return {"rows": rows, "data": data}


def all_pass(rows: Sequence[dict]) -> bool:
    return all(r["ok"] for r in rows)


def print_report(result: dict) -> None:
    rows = result["rows"]
    data = result["data"]
    cfg = data["config"]
    lat = data["liveness"]["lat"]
    print(f"\n=== Courage (勇气) - stability gate (preset {data['label']}) ===")
    print(f"    config mode={cfg['mode']} gate={cfg['gate']} opening={cfg['opening']} "
          f"gamma={cfg['gamma']} step={cfg['step_cost']} urgency={cfg['urgency']} "
          f"sweeps≤{cfg['br_sweeps']} round_total={cfg['round_total']}")
    print(f"    {len(data['liveness']['by_opp'])} opponents x "
          f"{len(data['liveness']['per_start'])} starts, "
          f"{data['liveness']['games']} games / {data['liveness']['decisions']} decisions")
    cols = [("Dimension", 9), ("Metric", 22), ("Observed", 56), ("Threshold", 30), ("Pass", 6)]
    head = "".join(_pad(n, w) for n, w in cols)
    print(head)
    print("-" * _w(head))
    last = None
    for r in rows:
        dim = r["dim"] if r["dim"] != last else ""
        last = r["dim"]
        vals = [dim, r["metric"], r["actual"], r["threshold"],
                "PASS" if r["ok"] else "FAIL"]
        aligns = ["left", "left", "left", "left", "right"]
        print("".join(_pad(v, w, a) for v, (_, w), a in zip(vals, cols, aligns)))

    fails = [r for r in rows if not r["ok"]]
    print()
    if fails:
        print(f"Overall FAIL ({len(fails)} checks failed):"
              + "；".join(f"{r['dim']}/{r['metric']}" for r in fails))
    else:
        print(f"Overall PASS ({len(rows)}/{len(rows)} checks passed)")


# ── Preset acceptance (against bench's exact oracle) ──

def _bench_rows(cfg: PlayerConfig, starts: Sequence[Tuple[int, int]],
                games: int, seed: int, zoo_n: int) -> Dict[Tuple[int, int], dict]:
    """13 patterns + zoo_n sampled styles: win rate, regret per game, timeouts."""
    from courage.bots.style_profiles import sample_zoo
    from courage.solvers.aug_mdp import oracle_for
    from tools.bench import bench_spec, bench_zoo

    oracles = {n: oracle_for(OPPONENTS[n]) for n in names()}
    profiles = sample_zoo(zoo_n, seed=seed, alpha=1.0, sharpness=2.0)
    out: Dict[Tuple[int, int], dict] = {}
    for start in starts:
        tp = {"wins": 0, "games": 0, "timeouts": 0, "reg": 0.0, "dec": 0}
        for name in names():
            tal = bench_spec(cfg, OPPONENTS[name], games, CAP, start, seed,
                             oracles[name])
            tp["wins"] += tal.wins
            tp["games"] += tal.games
            tp["timeouts"] += tal.timeouts
            tp["reg"] += tal.reg_sum
            tp["dec"] += tal.reg_n
        tz, v_star = bench_zoo(cfg, profiles, games, CAP, start, seed, True)
        out[start] = {
            "pattern_win": tp["wins"] / tp["games"],
            "pattern_regret": tp["reg"] / tp["games"],
            "pattern_regret_dec": tp["reg"] / tp["dec"] if tp["dec"] else 0.0,
            "pattern_decisions": tp["dec"],
            "pattern_timeouts": tp["timeouts"],
            "zoo_win": tz.win_rate, "zoo_regret": tz.regret_per_game,
            "zoo_regret_dec": tz.regret_per_decision,
            "zoo_timeouts": tz.timeouts, "v_star": v_star,
        }
    return out


def compare_presets(labels: Sequence[str], starts: Sequence[Tuple[int, int]],
                    games: int, seed: int, zoo_n: int) -> dict:
    """Accept ``stable`` with the current default config as the reference (and show ``sharp`` alongside)."""
    cfgs = {"default": PlayerConfig()}
    for lab in labels:
        if lab != "default":
            cfgs[lab] = preset(lab)

    results: Dict[str, Dict[Tuple[int, int], dict]] = {}
    for lab, cfg in cfgs.items():
        t0 = time.time()
        results[lab] = _bench_rows(cfg, starts, games, seed, zoo_n)
        print(f"    [{lab}] {time.time() - t0:.1f}s", flush=True)

    verdicts: Dict[str, bool] = {}
    base = results.get("default")
    for lab in cfgs:
        ok = True
        for start in starts:
            r = results[lab][start]
            if r["pattern_timeouts"] or r["zoo_timeouts"]:
                ok = False
            if base is not None and lab != "default":
                b = base[start]
                if r["pattern_win"] + 1e-9 < b["pattern_win"]:
                    ok = False
                if r["pattern_regret"] > b["pattern_regret"] * 1.10 + 1e-9:
                    ok = False
                if r["zoo_regret"] > b["zoo_regret"] * 1.10 + 1e-9:
                    ok = False
        verdicts[lab] = ok

    print(f"\n=== Preset acceptance (13 patterns + {zoo_n} sampled styles, {games} games, seed={seed}) ===")
    print("    Reference = current default PlayerConfig(); regret uses the exact solvers/aug_mdp oracle")
    cols = [("Preset", 8), ("Start", 6), ("Pattern win", 10), ("reg/game", 9),
            ("reg/decision", 9), ("zoo win", 9), ("zoo reg/game", 11),
            ("zoo reg/dec", 11), ("TO", 5), ("Pass", 5)]
    head = "".join(_pad(n, w, "right" if i else "left")
                   for i, (n, w) in enumerate(cols))
    print(head)
    print("-" * _w(head))
    for lab in cfgs:
        for start in starts:
            r = results[lab][start]
            vals = [lab, f"{start[0]},{start[1]}",
                    f"{r['pattern_win']*100:.1f}%", f"{r['pattern_regret']:.4f}",
                    f"{r['pattern_regret_dec']:.4f}",
                    f"{r['zoo_win']*100:.1f}%", f"{r['zoo_regret']:.4f}",
                    f"{r['zoo_regret_dec']:.4f}",
                    str(r["pattern_timeouts"] + r["zoo_timeouts"]),
                    "PASS" if verdicts[lab] else "FAIL"]
            aligns = ["left", "left"] + ["right"] * 8
            print("".join(_pad(v, w, a) for v, (_, w), a in zip(vals, cols, aligns)))

    print("\n    Acceptance: timeouts=0; win rate >= default; regret/game <= default*1.10 (patterns and zoo)")
    print("    Caveat: regret/game is per game, while opening-book decisions are **not counted** in regret -")
    print("              opening='off' moves the first move into the regret ledger, structurally inflating reg/game;")
    print("              compare like-for-like using reg/decision.")
    print("    stable pins only stability fields; everything else follows default (see courage/presets.py)")
    print("    (currently identical, stable = default). lean/sharp are trade-off baselines; verdicts are advisory.")
    for lab in cfgs:
        if lab != "default":
            tag = "Accept" if lab == "stable" else "Reference"
            print(f"    {lab:8s} {tag} {'PASS' if verdicts[lab] else 'FAIL'}")
    return {"results": {k: {f"{s[0]},{s[1]}": v for s, v in d.items()}
                        for k, d in results.items()},
            "verdicts": verdicts}


# ── Cross-config matrix: is stability a private property of "the default config"? ──

def check_config_matrix(games: int = 4, starts: Optional[Sequence[Tuple[int, int]]] = None,
                        seed: int = 1) -> List[dict]:
    """Run a few short games for each of bench's model configs and see where the timeouts land.

    Why this is needed: ``PlayerConfig`` is public, so ablations/evaluations will use
    ``type_posterior=False, context_file=""`` (bench's ``hand`` model).
    If stability only holds for the default channel set, that is a **config-level** risk and must
    be written into the report rather than assumed away.
    """
    from tools.bench import MODELS, model_config

    starts = list(starts or STARTS)
    entries = [("mix (default)", PlayerConfig())]
    entries += [(m, model_config(m)) for m in MODELS]
    # A "looks most natural" layman config: trust only the GRU encoder, no type/context/mixture.
    # Measured: this one hits cap 100% of the time against converter at (0,0) — it must be listed,
    # otherwise the report would be lying.
    entries.append(("encoder-only",
                    PlayerConfig(type_posterior=False, context_file="",
                                 gate="switch", belief_source="encoder")))

    out = []
    for name, cfg in entries:
        live = check_liveness(cfg, names(), starts, games, CAP, seed)
        worst = [(s, r["timeouts"]) for s, r in live["per_start"].items() if r["timeouts"]]
        out.append({"model": name, "timeouts": live["timeouts"], "games": live["games"],
                    "max_rounds": live["max_rounds"], "worst": worst,
                    "mean_rounds": live["mean_rounds"], "ok": live["timeouts"] == 0})

    print(f"\n=== Configuration matrix ({games} games/cell, {len(starts)} starts) ===")
    cols = [("Config", 12), ("TO", 10), ("Max rounds", 10), ("Avg rounds", 10),
            ("Timeout distribution", 34), ("Pass", 5)]
    head = "".join(_pad(n, w, "right" if i else "left")
                   for i, (n, w) in enumerate(cols))
    print(head)
    print("-" * _w(head))
    for r in out:
        dist = "；".join(f"{s}:{t}" for s, t in r["worst"]) or "-"
        vals = [r["model"], f"{r['timeouts']}/{r['games']}", str(r["max_rounds"]),
                f"{r['mean_rounds']:.1f}", dist, "PASS" if r["ok"] else "FAIL"]
        aligns = ["left", "right", "right", "right", "left", "right"]
        print("".join(_pad(v, w, a) for v, (_, w), a in zip(vals, cols, aligns)))
    bad = [r["model"] for r in out if not r["ok"]]
    print("    Note: default production config = mix. Any cell with timeouts >0 means **this config** is unstable"
          " (not the code); avoid it when choosing a default.")
    print("    Scope: only built-in pipeline configs. Experimental channels (e.g. raw-move MLP) must be injected"
          " separately; do not extrapolate to 'all single channels deadlock'.")
    print("    " + ("All configs: 0 timeouts" if not bad else f"Unstable configs: {', '.join(bad)}"))
    return out


# ── CLI ──

def main() -> None:
    ap = argparse.ArgumentParser(description="Courage (勇气) - stability gate (PASS/FAIL table)")
    ap.add_argument("--preset", default="stable",
                    help="stable / sharp / default (or a PlayerConfig field name, see presets.py)")
    ap.add_argument("--games", type=int, default=12, help="Games per (opponent, start)")
    ap.add_argument("--starts", default="", help="e.g. '0,0 1,1 3,3 5,5' (four starts by default)")
    ap.add_argument("--opponents", default="", help="Comma-separated opponent names (all 13 by default)")
    ap.add_argument("--det-games", dest="det_games", type=int, default=3,
                    help="Games per (opponent, seed) for determinism checks")
    ap.add_argument("--trials", type=int, default=24, help="Random-state coverage trials")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--full", action="store_true", help="Extended run: 60 games/cell, 8 determinism trials")
    ap.add_argument("--json", default="", help="Write full results to JSON")
    ap.add_argument("--compare", action="store_true",
                    help="Preset acceptance: compare default/stable/sharp against the exact bench oracle")
    ap.add_argument("--compare-games", dest="compare_games", type=int, default=30,
                    help="Acceptance requires >=30 games/opponent")
    ap.add_argument("--zoo", type=int, default=8, help="How many styles to sample during acceptance")
    ap.add_argument("--matrix", action="store_true",
                    help="Cross-config matrix: short runs of bench hand/type/context/hybrid/mix to locate timeouts")
    ap.add_argument("--matrix-games", dest="matrix_games", type=int, default=4,
                    help="Games per (opponent, start) in the matrix")
    args = ap.parse_args()

    if args.preset in ("default",):
        cfg = PlayerConfig()
    else:
        try:
            cfg = preset(args.preset)
        except KeyError:
            raise SystemExit(f"Unknown preset {args.preset}; available: default/stable/sharp")

    starts = ([(int(a), int(b)) for a, b in
               (s.split(",") for s in args.starts.split())] if args.starts else STARTS)
    opp_names = ([s.strip() for s in args.opponents.split(",") if s.strip()]
                 if args.opponents else names())
    unknown = [n for n in opp_names if n not in OPPONENTS]
    if unknown:
        raise SystemExit(f"Unknown opponent {unknown}; available: {sorted(OPPONENTS)}")

    games = 60 if args.full else args.games
    det_games = 8 if args.full else args.det_games
    trials = 60 if args.full else args.trials

    t0 = time.time()
    result = run_suite(cfg, args.preset, opp_names, starts, games, det_games,
                       trials, args.seed)
    print_report(result)
    elapsed = time.time() - t0
    print(f"    Elapsed {elapsed:.1f}s ({result['data']['liveness']['games']} games)")

    out = {"suite": result["data"], "rows": result["rows"], "seconds": elapsed}
    if args.matrix:
        out["matrix"] = check_config_matrix(args.matrix_games, starts, args.seed)
    if args.compare:
        cmp_res = compare_presets(["stable", "sharp"], [s for s in starts
                                                       if s in [(1, 1), (3, 3)]] or [(1, 1), (3, 3)],
                                  args.compare_games, args.seed, args.zoo)
        out["compare"] = cmp_res
        print(f"\n    Total elapsed {time.time() - t0:.1f}s")

    if args.json:
        path = args.json if os.path.isabs(args.json) else os.path.join(_ROOT, args.json)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print(f"    written {path}")

    ok = all_pass(result["rows"])
    if args.compare and "verdicts" in out.get("compare", {}):
        ok = ok and out["compare"]["verdicts"].get("stable", True)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
