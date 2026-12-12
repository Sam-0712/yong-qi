"""Solvers: exact best response / augmented-MDP oracle / equilibrium / multi-channel risk BR.

- ``best_response.py``  36-state exact BR (one-sided MDP value iteration)
- ``aug_mdp.py``        exact value oracle after folding the opponent's genuinely-used
                        phases into the state (evaluation baseline)
- ``br_channels.py``    risk BR over multi-channel opponent models (channel-disagreement pricing)
- ``equilibrium.py``    batch Hedge to solve for the Nash equilibrium (safety net / reference)
"""
