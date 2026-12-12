"""Storage layer: compact artifacts and cross-session beliefs.

Note: do not trigger DB initialisation at package import time, to avoid side effects.
"""

from . import artifacts

__all__ = ["artifacts"]
