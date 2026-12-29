"""Named ``PlayerConfig`` presets: ``stable`` (never breaks) and ``sharp`` (squeeze out a bit more).

Why a separate file
-------------------
The defaults in ``courage/pipeline.py`` are **the external contract** (production, evaluation
and the web all read them); presets are an **explicitly chosen** overlay: the caller writes
``build_player(stable())`` to get a set of parameters validated by measurement in
``tools/stable.py``, without touching a single default line.

    from courage.pipeline import build_player
    from courage.presets import stable, sharp
    build_player(stable())          # robustness first
    build_player(sharp())           # exploitation first, the opening move may skip the opening book
    build_player(stable(seed=7))    # temporary override on top of a preset

Where the numbers come from
---------------------------
They are not made up: every field was run over 13 patterns x start states
(0,0)/(1,1)/(3,3)/(5,5); changes that would break stability or clearly drop the win rate
are written below. Measurement records are in ``data/experiments/stable_report.json``
and ``tools/stable.py --compare``.

``stable``: pin only the fields that "break stability"
------------------------------------------------------
The remaining fields (model channels, calibration, memory) **follow the pipeline
defaults**, so when someone improves the default config ``stable`` benefits automatically
instead of being stuck on an old version because I copied the defaults once.

    field           value   why pinned (measured)
    --------------  ------  ------------------------------------------------------------
    anti_loop       True    the only anti-mirror-deadlock mechanism. Turning it off does not
                            time out immediately (13 patterns x 520 games, 0 timeouts), but
                            (1,1) can no longer walk itself out of the cycle -- this is insurance
    loop_risk       0.9     when cycle breaking, pick a "change the qi" move with probability
                            0.9: measured after cycle breaking 88.9% of states really progress
                            (3.7% of decisions trigger cycle breaking)
    opening         "safe"  the opening move comes from the opening book, not BR -- guards
                            against "the opponent playing off our opening move"
    round_total     10      round-annealing baseline. The exact equilibrium game length is
                            4-11 rounds by start state ((3,3) mean 5.4 / median 4, (1,1) 9.3,
                            (5,5) 11.3) — mode-0 equilibrium self-play; games against the
                            scripted patterns are shorter (~4-6 rounds). At 15 the ramp only
                            reached p=0.29 at the (3,3) median (step_cost x1.87), at 10 it
                            reaches p=0.44 (x2.33), so the ramp steepens inside the typical
                            game rather than starting after it. Changing it to 1 (p=1 from
                            the first move) measured (1,1) win rate 96% -> 79%, showing
                            annealing is not decoration
    urgency         3.0     late-game step_cost x4, forcing out a breakthrough move; set to 0
                            there is no gain
    step_cost       0.03    same as above; set to 0 it only slightly lowers regret at (3,3),
                            not worth the risk
    zero_penalty    0.15    zero penalty. Lowering it to 0.05 sends strong's regret from
                            0.086 to 2.75 ((1,1), 20 games) -- this one is a hard constraint,
                            not a normal knob
    gamma           0.95    matches the exact oracle (solvers/aug_mdp.DEFAULT_GAMMA);
                            0.98 only pushes the value function away from the evaluation baseline
    br_sweeps       600     value-iteration cap. Measured p99/max convergence steps are 53, so
                            600 is pure fallback; it is also the **upper bound on decision
                            time** (p99 measured 4.3ms)
    channel_kappa   0.0     pricing channel disagreement measured no gain (br_channels docs),
                            stay risk neutral
    mix_prior       0.02    channel-weight floor, keeps one channel from being permanently
                            killed by a single coincidence
    gate            "mix"   keep at least two channels in the opponent model (default assembly,
                            pinned against drift). History: before the refactor the tree only
                            trusted the GRU encoder (gate="switch", type_posterior=False,
                            context_file="") and at (0,0) hit cap=99 in **30/30 games** against
                            converter/pressure/alternate_low (the encoder estimated 吐气 at a
                            0-qi position at 50-70%, BR thought 馒头 at (1,1) was the winning
                            move, and both sides mirrored into a 2-cycle fixed point). **Not
                            reproducible after the refactor**: same setup 0/260, (0,0) at most
                            21 rounds (suspected to be related to removing the threats ghost
                            term, not verified by bisection). So this is now a "conservative
                            assembly", no longer evidence that "a single channel always dies"
    type_posterior  True    same as above: the type posterior is the main source of information
                            for breaking the mirror
    mix_hand        False   it once froze as a single channel (gate="switch"); mixing it in also
                            has no measured gain (existing conclusion: logloss worse than
                            uniform). One less unvalidated channel
    mix_uniform     True    keep the "unstructured" channel. Removing it (``lean()``) improves
                            the style zoo ((3,3) 0.550->0.357), but two's (3,3) win rate drops
                            78%->25% and random 0.296->0.645 -- that is a real gap, not
                            bookkeeping noise

    The "single channel = dead corner" above only holds for channels at **factor/category
    granularity**. The raw-move next-step predictor is not in this dead corner: exp-gru's MLP
    single channel (gate="switch", robust=0) re-measured on 4 start states x 195 games ->
    0 timeouts, degeneracy 0, at most 28 rounds; (0,0) paired over 390 games gave 380 wins vs
    361 for the counting channel (p≈0.001). Compressing the same weights into a category table
    fell back to 73/57 wins/losses, still 0 timeouts. So channel choice depends on
    **prediction granularity**, not just the number of channels.

``sharp``: relax shaping + hand the opening move to BR
-----------------------------------------------------
    step_cost 0.03 -> 0.02, urgency 3.0 -> 2.0
        deduct a little less of the "stall for rounds" shaping tax; regret/game (1,1) 0.157->0.154,
        (3,3) 0.158->0.143 (13 patterns x 20 games, seed=1), win rate unchanged.
    opening "safe" -> "off"
        the opening move is decided by BR. **This is the biggest difference**: 13 patterns (3,3)
        win rate 80.2% -> 96.5% (40 games/pattern, seed=7; 86% -> 97% with seed=1).
        The cost is that the opening can be back-solved by the opponent from the book, and the
        style zoo's (3,3) regret is also slightly higher (0.486 -> 0.609). So it only suits
        "exploitation first", not the default.
    br_sweeps 600 -> 1200
        leaves headroom for complex channel combinations; measured never hit the cap, pure insurance.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Callable, Dict

from .pipeline import PlayerConfig

# Stability invariants: change them and things may "break"; no drift of the defaults accepted.
STABLE_PINS: Dict[str, Any] = {
    # no deadlock
    "anti_loop": True,
    "loop_risk": 0.9,
    "opening": "safe",
    "round_total": 10,
    "urgency": 3.0,
    "step_cost": 0.03,
    "zero_penalty": 0.15,
    # convergence / decision-time upper bound
    "gamma": 0.95,
    "br_sweeps": 600,
    # risk preference
    "channel_kappa": 0.0,
    "mix_prior": 0.02,
    # opponent-model channel assembly (see docstring: single channel = freeze at 0 qi)
    "gate": "mix",
    "type_posterior": True,
    "mix_hand": False,
    "mix_uniform": True,
}

# sharp = stable + these changes (see the measured numbers in the module docstring)
SHARP_DELTA: Dict[str, Any] = {
    "step_cost": 0.02,
    "urgency": 2.0,
    "opening": "off",
    "br_sweeps": 1200,
}


def stable(**over: Any) -> PlayerConfig:
    """Robustness first: pin the fields whose change would break "never fails"; the rest follow the defaults.

    Measured (``python -m tools.stable --preset stable``):
    13 patterns x 4 start states x 12 games, 0 timeouts, decision p99 < 30ms, identical move
    sequence game by game for the same seed, no anomalies across the 36 grid states, 17/17 PASS.

    **Bit-for-bit identical** to the current defaults (including ``mix_uniform=True``): it is a
    "validated snapshot", not another pattern. If you want to drop the "unstructured" channel
    (less regret out of distribution, but two/random fall hard) use ``lean()``; that one you
    bear the consequences of yourself.
    """
    return replace(PlayerConfig(), **{**STABLE_PINS, **over})


def sharp(**over: Any) -> PlayerConfig:
    """Exploitation first: deduct less shaping tax, hand the opening move to BR, leave more value-iteration headroom.

    Where it earns more than ``stable`` is concentrated in the cell where the **opening is locked
    by the opening book**: 13 patterns (3,3) win rate +11~16pp; the cost is a predictable opening
    move and slightly higher (3,3) regret on the style zoo.
    """
    return replace(stable(), **{**SHARP_DELTA, **over})


def lean(**over: Any) -> PlayerConfig:
    """Trust only the two structured channels (type + context) and drop "unstructured".

    Measured (40 games/opponent, regret/game):
        start    zoo          two          random       defensive
        1,1      0.675→0.613  0.098→0.047  0.515→0.729  0.738→0.469
        3,3      0.550→0.357  0.420→1.468  0.296→0.645  0.720→0.541
    I.e. **clearly better out of distribution (style zoo) and against defensive, clearly worse
    against two/random**. Suits the case "the opponent definitely has a pattern but no script";
    the default still uses stable (keep uniform as the fallback).
    """
    return replace(stable(), mix_uniform=False, **over)


PRESETS: Dict[str, Callable[..., PlayerConfig]] = {
    "stable": stable,
    "lean": lean,
    "sharp": sharp,
}


def preset(name: str, **over: Any) -> PlayerConfig:
    """Get a preset by name; an unknown name raises ``KeyError`` (no silent fallback)."""
    return PRESETS[name](**over)


__all__ = ["STABLE_PINS", "SHARP_DELTA", "stable", "lean", "sharp",
           "preset", "PRESETS"]
