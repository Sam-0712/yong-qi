"""One command: verify / rebuild the corpus and artifacts that 5.0 needs.

Background: ``data/`` is ignored by .gitignore, so changing machines or cleaning once
silently breaks the whole learning chain — when a file is missing, ``pipeline.py``
falls back automatically (no encoder → hand-written beliefs, no context model → no
hybrid built) **without error and without warning**, so the default config is actually
running "the type posterior of 9 hand-written scripts" while you think you are running
a learned opponent model. This tool turns that into a single command.

Usage
-----
    python -m tools.repro --check              # only inspect the current state (writes no files)
    python -m tools.repro --build              # rebuild the corpus + context artifacts
    python -m tools.repro --build --games 5000 # shrink the corpus size (quick smoke test)

Note
----
``--build`` overwrites ``data/corpus/corpus_*.jsonl`` and ``data/artifacts/context_*.json``.
Rebuild chain: gen_corpus(scripts) → gen_corpus(styles) → merge → train_context(holdout) → train_context(full).
The feature spec (``--moves raw --hist opp2 --gating 16 --no-qa-full``) is hard-coded in
``FEATURE_ARGS``; it must match ``meta.feature`` of ``data/artifacts/context_all.json``,
otherwise the code refuses to load.
The encoder (``encoder_gru.json``) is outside this tool's rebuild scope; it is trained by
``tools/encoder.py``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from typing import List, Tuple

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

CORPUS = "data/corpus/corpus_v1.jsonl"           # base material: pure scripted patterns
CORPUS_STYLES = "data/corpus/corpus_styles_v1.jsonl"  # supplement from style sampling (out-of-distribution coverage)
CORPUS_V2 = "data/corpus/corpus_v2.jsonl"        # what training actually uses = the two concatenated
CONTEXT_HOLDOUT = "data/artifacts/context_holdout.json"
CONTEXT_ALL = "data/artifacts/context_all.json"
ENCODER = "data/artifacts/encoder_gru.json"
OPENING = "data/artifacts/opening_mode0_balanced.json"


def _abs(p: str) -> str:
    return p if os.path.isabs(p) else os.path.join(_ROOT, p)


REQUIRED: List[Tuple[str, str, bool]] = [
    (CORPUS, "Mixed-play corpus (scripted patterns)", True),
    (CORPUS_STYLES, "Style-sampled corpus (OOD coverage)", False),
    (CORPUS_V2, "Merged training corpus", True),
    (CONTEXT_HOLDOUT, "Context model (holdout evaluation)", True),
    (CONTEXT_ALL, "Context model (deployed, train-all)", True),
    (ENCODER, "GRU sequence encoder (optional: falls back to hand belief)", False),
    (OPENING, "Opening book (optional: built-in safe distribution)", False),
]


def _size(p: str) -> str:
    n = os.path.getsize(p)
    return f"{n/1024/1024:.2f} MB" if n >= 1024 * 1024 else f"{n/1024:.0f} KB"


def check() -> bool:
    ok = True
    print(f"Repo root: {_ROOT}\n")
    print(f"{'Status':<6}{'File':<44}{'Size':>10}  Description")
    print("-" * 96)
    for rel, desc, hard in REQUIRED:
        p = _abs(rel)
        if os.path.exists(p):
            print(f"{'OK':<6}{rel:<44}{_size(p):>10}  {desc}")
        else:
            print(f"{'MISSING':<6}{rel:<44}{'-':>10}  {desc}")
            if hard:
                ok = False
    if not ok:
        print("\nThe MISSING items above are required: run python -m tools.repro --build")

    # Read out the key metrics carried by the artifact, so that "file exists but the content is wrong" cannot slip through
    for rel in (CONTEXT_HOLDOUT, CONTEXT_ALL):
        p = _abs(rel)
        if not os.path.exists(p):
            continue
        try:
            blob = json.load(open(p, encoding="utf-8"))
        except Exception as exc:                      # noqa: BLE001
            print(f"\n{rel} read failed: {exc}")
            continue
        meta = blob.get("meta", {})
        m = meta.get("metrics") or {}
        n_keys = {lv: len(v) for lv, v in (blob.get("levels") or {}).items()}
        print(f"\n{rel}")
        print(f"  corpus={meta.get('corpus')} games={meta.get('games')} "
              f"train={meta.get('train')} test={meta.get('test')} "
              f"holdout={meta.get('holdout')} train_all={meta.get('train_all')}")
        print(f"  keys={n_keys}")
        if m:
            print(f"  test logloss={m.get('logloss'):.4f} acc={m.get('acc'):.3f} "
                  f"uniform={m.get('uniform'):.4f}")
            for pol, ps in (m.get("per_policy") or {}).items():
                if pol in (meta.get("holdout") or []):
                    print(f"    holdout {pol:<14} logloss={ps['logloss']:.4f} "
                          f"acc={ps['acc']:.3f} n={ps['n']}")
    return ok


def _run(module: str, *args: str) -> None:
    cmd = [sys.executable, "-m", module, *args]
    print(f"\n$ {' '.join(cmd)}")
    res = subprocess.run(cmd, cwd=_ROOT)
    if res.returncode != 0:
        raise SystemExit(f"{module} failed (exit={res.returncode})")


# The single source of truth for the training feature spec (must match the meta of data/artifacts/context_all.json).
# Rationale: the exp-context ablation — among the three fixes, "use the opponent's own history (hist=opp2)"
# contributes the most, and it fixes sparsity and distribution shift at once (the old keys mixed in our own
# moves and qa, while "our side" in the corpus is a bot).
FEATURE_ARGS = ["--moves", "raw", "--hist", "opp2", "--gating", "16", "--no-qa-full"]


def _concat(*paths: str, out: str) -> None:
    dst = _abs(out)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, "wb") as fh:
        for p in paths:
            src = _abs(p)
            if not os.path.exists(src):
                raise SystemExit(f"Missing corpus: {src}")
            with open(src, "rb") as f:
                fh.write(f.read())
    print(f"  merged -> {out}")


def build(games: int, seed: int) -> None:
    _run("tools.gen_corpus", "--games", str(games), "--seed", str(seed),
         "--out", CORPUS)
    # style-sampling supplement (about 30% of the base): give "opponents with a bias but no script" some coverage
    _run("tools.gen_corpus", "--games", str(max(1, games * 3 // 10)),
         "--style-frac", "1.0", "--style-pool", "256",
         "--style-seed", "900001", "--out", CORPUS_STYLES)
    _concat(CORPUS, CORPUS_STYLES, out=CORPUS_V2)
    # holdout version: hold out pressure/alternate_low by policy name, to inspect generalization
    _run("tools.train_context", "--corpus", CORPUS_V2,
         "--holdout", "pressure,alternate_low", *FEATURE_ARGS,
         "--out", CONTEXT_HOLDOUT)
    # deployment version: train on everything
    _run("tools.train_context", "--corpus", CORPUS_V2, "--train-all", *FEATURE_ARGS,
         "--out", CONTEXT_ALL)


def main() -> None:
    ap = argparse.ArgumentParser(description="Courage (勇气) - corpus and artifact verification/rebuild")
    ap.add_argument("--check", action="store_true", help="Verify current state only")
    ap.add_argument("--build", action="store_true", help="Rebuild corpus + context artifacts")
    ap.add_argument("--games", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if not args.check and not args.build:
        args.check = True
    if args.build:
        build(args.games, args.seed)
        print()
    ok = check()
    if args.build and ok:
        print("\nAll artifacts present. Next: python -m tools.bench --models type,context,hybrid")


if __name__ == "__main__":
    main()
