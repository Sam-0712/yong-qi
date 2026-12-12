# Courage (勇气)

Stable release: **5.0**. This is the public, English-language snapshot;
development and testing continue in the private `yong-qi-game` repository.

A small two-player strategy game, plus the AI that plays it: an exact
best-response engine driven by a mixture of learned opponent models.

The game is tiny by design — the whole decision core is a 36-state MDP — so the
interesting problem is not search but **modelling the opponent**. This repository
contains only the stable release; the algorithm, its derivation and the measured
results live in the [project wiki](https://github.com/Sam-0712/yong-qi/wiki).

## Requirements

- Python 3.10+
- `numpy` (the `learning` and `solvers` layers); everything else is stdlib.

```bash
pip install -e .
```

## Layout

```
courage/
  core/        game rules, state space, move table
  solvers/     exact best response, augmented-MDP oracle, equilibrium
  learning/    opponent-model channels (belief factors, type posterior, n-gram context)
  policy/      opening book, difficulty/style/noise knobs
  storage/     artifact and cross-session belief persistence
  pipeline.py  the single entry point: PlayerConfig -> CouragePlayer
  presets.py   named configurations (stable / lean / sharp)
tools/
  repro.py          verify or rebuild the corpus and model artifacts
  bench.py          per-decision regret against an exact oracle + win rates
  stable.py         stability gate (timeouts, latency, determinism, coverage)
  trace.py          round-by-round decision dump
  gen_corpus.py     corpus generation
  train_context.py  opponent-model training
  encoder.py        sequence-encoder training
  opening_mc.py     opening-book construction
```

## Quick start

```bash
# 1. check that the local artifacts exist (they are not in git)
python -m tools.repro --check

# 2. rebuild corpus + opponent model if needed (~1-2 min)
python -m tools.repro --build --games 20000

# 3. evaluate
python -m tools.bench --models default,mix --games 40
python -m tools.bench --zoo 8 --start 1,1 --opening off

# 4. stability gate (exit code 1 on failure)
python -m tools.stable

# 5. inspect a single game
python -m tools.trace --style converter --model default --start 1,1
```

## Using it

```python
from courage.pipeline import build_player
from courage.presets import stable

player = build_player(stable())          # or PlayerConfig() for defaults
move = player.act(my_qi, opp_qi)          # returns a move name
player.observe(my_qi, opp_qi, my_move, opp_move)
```

Move names are Chinese (`吐气` `馒头` `双馒` `雷切` `螺旋环` `咏春` `防御` `跳` `无气拨`)
because they are the action identifiers used throughout the game and its data.

## Not in the repository

`data/` (corpus, artifacts, records), `tests/`, `tools/exp_*.py` (one-off
experiment drivers), `web/` (browser demo, abandoned) and `attic/` (archived
docs) are deliberately ignored. They stay on the developer's disk and are
reproducible through `tools/repro.py`.

## Repository

- This repository contains only the stable 5.0 snapshot on `main`.
- Development history and future work live in the private `yong-qi-game` repository.
- Dependency updates are managed by Dependabot.
