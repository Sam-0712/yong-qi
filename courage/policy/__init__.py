"""Policy layer: difficulty/style/noise (performance knobs) + opening book + mixing utilities.

"Style" here means the overall modulation of **our** output distribution
(``PlaySettings.style``); it is the same concept as "the opponent's overall attack/defense
preference" in ``bots/style_profiles.py``, used in two different ways.
"""

from .settings import PlaySettings, STYLE_BIAS, apply_settings

__all__ = ["PlaySettings", "STYLE_BIAS", "apply_settings"]
