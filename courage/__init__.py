"""Courage -- algorithm and engineering for the game of the same name.

Decision chain (5.0):
    history/sequence -> opponent-model channels (pattern scripts / context n-gram /
                        hand-written belief factors / uniform)
                     -> channel mixture (exponential weighting by predictive likelihood)
                     -> exact best response (36-state value iteration)
                     -> difficulty / our style / noise (presentation layer)

Engineering conventions:
  - only the learning and solvers layers depend on numpy; core/bots/policy/storage
    stay usable with the standard library alone
  - artifacts live in data/artifacts/ (git-ignored); verify or rebuild them with
    ``python -m tools.repro``
  - the single evaluation entry point is ``python -m tools.bench`` (exact 36-state
    oracle + per-decision regret)
"""

__version__ = "5.0.0"
