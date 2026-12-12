"""Learning layer: belief factors + opponent-model channels (type posterior / context / mixture / sequence encoder).

Channels can be stacked: ``MixtureOpponentModel`` exponentially weights a few of them
by predictive likelihood and mixes them, and then ``solvers/br_channels.py`` prices
the per-channel disagreement.
"""

from .belief import BeliefTracker
from .type_model import OpponentTypeModel
from .context_model import ContextOpponentModel
from .hybrid_model import HybridOpponentModel
from .mixture_model import MixtureOpponentModel, UniformChannel

__all__ = ["BeliefTracker", "OpponentTypeModel", "ContextOpponentModel",
           "HybridOpponentModel", "MixtureOpponentModel", "UniformChannel"]
