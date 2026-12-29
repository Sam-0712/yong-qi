"""Courage 5.0 decision chain -- the unified entry point.

Wraps the finalized chain into one reusable object:
    sequence -> (single GRU) belief factor -> calibration (tau/floor) -> analytic BR -> difficulty/style/noise
Optional: cold-start prior, cross-session SQLite memory, hand-written belief or encoder belief.

A single PlayerConfig decides everything; CouragePlayer exposes act/observe/reset,
ready for a game loop (compatible with agents.run_duel).
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from typing import Dict, Optional

from .agents import PRIORS, OnlineBRAgent
from .policy.settings import PlaySettings

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _resolve(path: str) -> str:
    return path if os.path.isabs(path) else os.path.join(_ROOT, path)


@dataclass
class PlayerConfig:
    mode: int = 0
    belief_source: str = "encoder"            # "encoder" or "hand"
    encoder_file: str = "data/artifacts/encoder_gru.json"
    tau: float = 2.0                          # calibration: sharpening
    floor: float = 0.0                        # calibration: small-probability truncation
    gamma: float = 0.95
    step_cost: float = 0.03
    br_sweeps: int = 600
    # performance knobs
    difficulty: float = 1.0
    style: str = "balanced"
    noise: float = 0.0                        # uniform-mix sampling noise; 0.0 in both modes (mode 1 at 0.3 was measured to cost 11-14pp win rate with no timeout gain)
    # opponent model: type posterior (default) or context learning model (preferred when context_file is non-empty)
    type_posterior: bool = True
    context_file: str = "data/artifacts/context_all.json"
    type_decay: float = 1.0                   # <1 forgets old evidence faster
    type_eps: float = 0.02                    # observation-likelihood floor (never veto a type outright)
    type_smooth: float = 0.02
    # channel assembly: "switch"=hard switch (legacy) / "mix"=mix after exponential weighting by predictive likelihood
    gate: str = "mix"
    mix_eta: float = 1.0                      # 1=Bayesian model averaging; <1 is more conservative
    mix_decay: float = 1.0                    # <1 forgets old evidence faster (non-stationary opponent)
    mix_prior: float = 0.02                   # weight floor, keeps one channel from being permanently killed
    mix_null: float = 0.4                     # prior of the "unstructured" null hypothesis (uniform channel)
    mix_hand: bool = False                    # 14-factor hand-written belief: measured logloss worse than uniform, off by default
    mix_uniform: bool = True                  # keep the "unstructured" channel: removing it drops two/random noticeably
    channel_kappa: float = 0.0                # channel-disagreement pricing: 0=risk neutral, 1=pure maximin
    # anti-targeting (see the design note "Courage 5.0 algorithm fix: targeting holes")
    opening: str = "safe"                     # "safe"=sample the opening book / "off"=BR decides the opening move
    zero_penalty: float = 0.15                # zero penalty: discount the continuation value of pushing qi to 0
    loop_risk: float = 0.9                    # probability of picking a "change the qi" move when breaking a cycle
    round_total: int = 10                     # expected game length (round-annealing baseline); exact equilibrium length is 4-11 rounds by start state, pattern games are shorter (~4-6)
    urgency: float = 3.0                      # multiplier applied to step_cost in the late game
    shaping: bool = True                      # False=disable all shaping (step_cost/urgency/zero_penalty set to 0)
    anti_loop: bool = True                    # cycle detection (actively deviate on a local deadlock)
    # cold start & memory
    prior: str = "none"                       # PRIORS key
    decay: float = 0.85
    alpha: float = 0.20
    smooth: float = 0.05
    persist: bool = False
    opp_id: str = ""
    seed: int = 0
    # Appended last on purpose: adding a field in the middle of the dataclass would shift every
    # later positional argument (this class is documented as the external contract).
    opp_open_stats: Optional[Dict[str, float]] = None  # cross-game opponent opening counts; tilts the opening book by the first-round outcome against that prediction


def describe(cfg: PlayerConfig) -> str:
    return (f"[5.0] mode={cfg.mode} belief={cfg.belief_source} "
            f"tau={cfg.tau} step={cfg.step_cost} prior={cfg.prior} "
            f"type={'on' if cfg.type_posterior else 'off'} "
            f"style={cfg.style} diff={cfg.difficulty} noise={cfg.noise}")


class CouragePlayer:
    def __init__(self, cfg: Optional[PlayerConfig] = None):
        self.cfg = cfg or PlayerConfig()

        belief_like = None
        if self.cfg.belief_source == "encoder":
            path = _resolve(self.cfg.encoder_file)
            if os.path.exists(path):
                from .learning.seq_encoder import EncoderBelief, load_encoder
                model = load_encoder(path)
                belief_like = EncoderBelief(model, tau=self.cfg.tau,
                                            floor=self.cfg.floor,
                                            smooth=self.cfg.smooth)
            else:
                self.cfg.belief_source = "hand"  # encoder missing, fall back

        type_model = None
        if self.cfg.type_posterior:
            from .learning.type_model import OpponentTypeModel
            type_model = OpponentTypeModel(
                mode=self.cfg.mode, decay=self.cfg.type_decay,
                eps=self.cfg.type_eps, smooth=self.cfg.type_smooth)
        context_model = None
        if self.cfg.context_file:
            path = _resolve(self.cfg.context_file)
            if os.path.exists(path):
                from .learning.context_model import ContextOpponentModel
                context_model = ContextOpponentModel.load(path)
        if type_model is not None and context_model is not None:
            from .learning.hybrid_model import HybridOpponentModel
            type_model = HybridOpponentModel(type_model, context_model)
        elif type_model is None and context_model is not None:
            type_model = context_model

        self.agent = OnlineBRAgent(
            settings=PlaySettings(self.cfg.difficulty, self.cfg.style, self.cfg.noise),
            mode=self.cfg.mode, gamma=self.cfg.gamma,
            decay=self.cfg.decay, alpha=self.cfg.alpha, smooth=self.cfg.smooth,
            step_cost=self.cfg.step_cost, br_sweeps=self.cfg.br_sweeps,
            persist=self.cfg.persist, prior=PRIORS.get(self.cfg.prior),
            zero_penalty=self.cfg.zero_penalty,
            round_total=self.cfg.round_total,
            urgency=self.cfg.urgency, anti_loop=self.cfg.anti_loop,
            loop_risk=self.cfg.loop_risk,
            shaping=self.cfg.shaping,
            opening_book=self._opening_book(),
            opp_open_stats=self.cfg.opp_open_stats,
            belief_like=belief_like, type_model=type_model,
            rng=random.Random(self.cfg.seed),
            gate=self.cfg.gate, mix_eta=self.cfg.mix_eta,
            mix_decay=self.cfg.mix_decay, mix_prior=self.cfg.mix_prior,
            mix_null=self.cfg.mix_null, mix_hand=self.cfg.mix_hand,
            mix_uniform=self.cfg.mix_uniform,
            channel_kappa=self.cfg.channel_kappa,
        )

        if self.cfg.persist and self.cfg.opp_id and self.cfg.belief_source == "hand":
            from .storage.belief_store import load_belief
            bt = load_belief(self.cfg.opp_id)
            if bt is not None:
                self.agent.belief = bt

    def _opening_book(self):
        """Pick the opening book by style (one book per each of the five styles); with opening='off' leave it to BR."""
        if self.cfg.opening == "off":
            return None
        from .core.rules import get_valid_moves
        from .policy.opening import load_style_book
        legal = get_valid_moves(0 if self.cfg.mode == 1 else 3, mode=self.cfg.mode)
        return load_style_book(legal, self.cfg.mode, self.cfg.style)

    # Agent interface
    def act(self, own: int, opp: int) -> str:
        return self.agent.act(own, opp)

    def observe(self, own, opp, own_move, opp_move) -> None:
        self.agent.observe(own, opp, own_move, opp_move)

    def reset(self) -> None:
        self.agent.reset()

    def close(self) -> None:
        """Persist cross-session memory (hand-written belief only)."""
        if self.cfg.persist and self.cfg.opp_id and self.cfg.belief_source == "hand":
            from .storage.belief_store import save_belief
            save_belief(self.cfg.opp_id, self.agent.belief)

    def __repr__(self) -> str:
        return describe(self.cfg)


def build_player(cfg: Optional[PlayerConfig] = None) -> CouragePlayer:
    return CouragePlayer(cfg)
