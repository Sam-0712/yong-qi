"""Scripted adversarial opponents: generate adversarial samples in a planned way.

Real human data is scarce, so a set of bots covering the policy space (random/aggressive/
defensive/turtle/cycler/anti-jump/mirror) serves as training and evaluation opponents.
"""

from .scripts import (
    Bot, ALL_BOTS, bots_by_name, sample_policy, best_response,
)

__all__ = ["Bot", "ALL_BOTS", "bots_by_name", "sample_policy", "best_response"]
