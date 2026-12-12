"""Match agents and the arena.

A uniform Agent view: act(own_qi, opp_qi) / observe(own_qi, opp_qi, own_move, opp_move).
This way every agent starts from "own qi first", avoiding opponent-perspective mix-ups.

- BotAgent      : wraps a scripted bot (stateless, or keeps last_opp)
- TableAgent    : fixed policy table (equilibrium / BR artifact)
- ScriptedAgent : any scripted function (e.g. the "attack first, defend later" test)
- OnlineBRAgent : the core -- uses BeliefTracker to compress the history sequence into
                  factors, turns the factors into an opponent distribution each round and
                  re-solves BR (online exploitation)
"""

from __future__ import annotations

import random
from typing import Callable, Dict, List, Optional, Protocol, Tuple

from .bots.scripts import sample_policy
from .core.rules import judge, next_qi, get_valid_moves
from .core.state import MODE_STANDARD, QI_MAX
from .learning.belief import BeliefTracker
from .policy.settings import PlaySettings, apply_settings
from .solvers.best_response import solve_best_response
from .solvers.br_channels import solve_channel_br
from .solvers.equilibrium import build_tables


class Agent(Protocol):
    def act(self, own: int, opp: int) -> str: ...
    def observe(self, own: int, opp: int, own_move: str, opp_move: str) -> None: ...
    def reset(self) -> None: ...


# Cold-start prior: prior over opponent categories with no history (can be seen as a
# formalization of the 2.0/3.0 Monte-Carlo opening move).
PRIORS: Dict[str, Optional[Dict[str, float]]] = {
    "none": None,
    "balanced": {"attack": 3, "heavy": 2, "defense": 3, "dodge": 1, "exhale": 1, "noqi": 0},
    "aggressive": {"attack": 5, "heavy": 3, "defense": 1, "dodge": 0.5, "exhale": 0.5, "noqi": 0},
    "defensive": {"attack": 1, "heavy": 0.5, "defense": 6, "dodge": 3, "exhale": 1, "noqi": 0},
    "heavy": {"attack": 2, "heavy": 5, "defense": 2, "dodge": 0.5, "exhale": 1, "noqi": 0},
}


class BotAgent:
    def __init__(self, bot, mode: int = MODE_STANDARD, rng: Optional[random.Random] = None):
        self.bot = bot
        self.mode = mode
        self.rng = rng or random.Random()
        self.last_opp: Optional[str] = None

    def act(self, own, opp):
        return self.bot.act(own, opp, mode=self.mode,
                            last_opp=self.last_opp, rng=self.rng)

    def observe(self, own, opp, own_move, opp_move):
        self.last_opp = opp_move

    def reset(self):
        self.last_opp = None


class TableAgent:
    def __init__(self, table, settings: Optional[PlaySettings] = None,
                 mode: int = MODE_STANDARD, rng: Optional[random.Random] = None):
        self.table = table
        self.settings = settings or PlaySettings()
        self.mode = mode
        self.rng = rng or random.Random()

    def act(self, own, opp):
        legal = get_valid_moves(own, mode=self.mode)
        base = self.table.get((own, opp)) or {m: 1.0 / len(legal) for m in legal}
        return sample_policy(apply_settings(base, legal, self.settings), self.rng)

    def observe(self, *a):
        pass

    def reset(self):
        pass


class ScriptedAgent:
    def __init__(self, fn: Callable[[int, int, int], str],
                 rng: Optional[random.Random] = None):
        self.fn = fn
        self.rng = rng or random.Random()
        self.t = 0

    def act(self, own, opp):
        mv = self.fn(own, opp, self.t)
        self.t += 1
        return mv

    def observe(self, *a):
        pass

    def reset(self):
        self.t = 0


class OnlineBRAgent:
    """Exploitative agent that re-solves BR every round from online belief."""

    def __init__(self, settings: Optional[PlaySettings] = None,
                 mode: int = MODE_STANDARD, gamma: float = 0.95,
                 decay: float = 0.85, alpha: float = 0.20, smooth: float = 0.05,
                 step_cost: float = 0.03, br_sweeps: int = 600, persist: bool = False,
                 prior: Optional[Dict[str, float]] = None, prior_strength: float = 3.0,
                 zero_penalty: float = 0.0,
                 opening_book=None,
                 opp_open_stats: Optional[Dict[str, float]] = None,
                 round_total: int = 15,
                 urgency: float = 3.0, anti_loop: bool = True, loop_risk: float = 0.9,
                 belief_like=None, type_model=None,
                 gate: str = "switch", mix_eta: float = 1.0,
                 mix_decay: float = 1.0, mix_prior: float = 0.02,
                 mix_null: float = 0.4, mix_hand: bool = False,
                 mix_uniform: bool = True,
                 channel_kappa: float = 0.0, shaping: bool = True,
                 rng: Optional[random.Random] = None):
        # shaping=False: turn off every shaping term at once (step_cost / urgency / zero_penalty),
        # so BR optimizes the true win rate. The default True is bit-for-bit identical to the
        # old behavior and is only used for A/B experiments.
        if not shaping:
            step_cost, zero_penalty, urgency = 0.0, 0.0, 0.0
        self.shaping = shaping
        self.settings = settings or PlaySettings()
        self.mode = mode
        self.gamma = gamma
        self.step_cost = step_cost
        self.br_sweeps = br_sweeps
        self.zero_penalty = zero_penalty
        self.opening_book = opening_book
        self.opp_open_stats = opp_open_stats or {}
        self.type_model = type_model
        # channel-disagreement pricing: Q = (1-κ)·E_c[Q_c] + κ·min_c Q_c. 0 = risk neutral (equivalent to the old BR)
        self.channel_kappa = min(1.0, max(0.0, float(channel_kappa)))
        # ── round annealing ──
        # Measured deadlock: when both sides move by deterministic argmax they form a mirror cycle
        #   (0,0) 吐气 -> (1,1) 馒头 -> (0,0) 吐气 -> …   which can draw forever
        # The root cause is a constant "policy weight": the first rounds carry very little
        # information, yet π is already as "confident" as later on, so both sides fall into a
        # synchronized cycle at once; and a constant step_cost also makes "one more round"
        # painless. So all three quantities vary with progress p = elapsed rounds/expected length:
        #   noise(p): 0.30 at p=0 (more random, explore early) -> 0 at p=1 (execute the policy decisively)
        #   step_cost(p): 0.03 -> 0.03·(1+urgency) (the longer it drags the more it costs, forcing a breakthrough move)
        self.round_total = max(1, int(round_total))
        self.urgency = urgency
        self.anti_loop = anti_loop
        self.loop_risk = loop_risk
        self._hist = []          # [(state, our_move)], used for cycle detection
        self._last_opening = None
        self._start_qi = 0 if mode == 1 else 3
        self.rng = rng or random.Random()
        self.persist = persist
        if belief_like is not None:
            self.belief = belief_like
        else:
            self.belief = BeliefTracker(decay=decay, alpha=alpha, smooth=smooth,
                                        prior=prior, prior_strength=prior_strength)
        # Opponent-model assembly:
        #   "switch" = hard switch (HybridOpponentModel, legacy behavior, kept for A/B)
        #   "mix"    = mix after exponential weighting by predictive likelihood (MixtureOpponentModel)
        self.gate = gate
        if gate == "mix":
            self._install_mixture(mix_eta, mix_decay, mix_prior, mix_null,
                                  mix_hand, mix_uniform, mode)
        self.T = build_tables(mode)
        self._all = [(qa, qp) for qa in range(QI_MAX + 1) for qp in range(QI_MAX + 1)]
        self._last_br = None
        # For evaluation: the full information of the most recent decision (distribution/choice/whether it was the opening).
        # tools/bench.py uses it to compute per-decision regret -- take the expectation over the distribution to remove sampling noise.
        self.last_info: Optional[Dict[str, object]] = None

    def _install_mixture(self, eta: float, decay: float, prior_mix: float,
                         null_weight: float, include_hand: bool,
                         include_uniform: bool, mode: int) -> None:
        """Collect type / context / hand / uniform into one exponentially weighted mixture channel.

        If the layer above passes in a Hybrid (hard switch), it is **split apart** here into two
        independent channels -- the premise of mixing is that each channel scores independently,
        not that one of them does the routing first.
        """
        from .learning.mixture_model import (BeliefChannel, MixtureOpponentModel,
                                             UniformChannel)

        channels: Dict[str, object] = {}
        tm = self.type_model
        if tm is not None:
            inner_t = getattr(tm, "type_model", None)
            inner_c = getattr(tm, "context_model", None)
            if inner_t is not None or inner_c is not None:      # Hybrid
                if inner_t is not None:
                    channels["type"] = inner_t
                if inner_c is not None:
                    channels["context"] = inner_c
            else:
                channels["type"] = tm
        if include_hand:
            channels["hand"] = BeliefChannel(self.belief)
        if include_uniform:
            channels["uniform"] = UniformChannel()
        self.type_model = MixtureOpponentModel(
            channels, eta=eta, decay=decay, prior_mix=prior_mix,
            null_weight=null_weight, mode=mode)

    def _opp_policy_from_belief(self) -> Dict[Tuple[int, int], Dict[str, float]]:
        pol = {}
        for (qa, qp) in self._all:
            legal = get_valid_moves(qp, mode=self.mode)
            if self.type_model is not None:
                pol[(qa, qp)] = self.type_model.opp_weights(
                    qa, qp, legal, last_own=self.belief.last_own)
            else:
                pol[(qa, qp)] = self.belief.opp_weights(
                    legal, last_own=self.belief.last_own)
        return pol

    def opp_opening_pred(self) -> Optional[Dict[str, float]]:
        """Cross-game "opponent opening-move tendency" (normalized). Returns None with no data.

        The first game / opening move is itself an analyzable group: if the same opponent
        repeatedly opens with a certain move, its opening preference is stable and can serve as
        a prediction of its opening move.
        """
        s = sum(self.opp_open_stats.values())
        if s <= 0:
            return None
        return {m: v / s for m, v in self.opp_open_stats.items() if v > 0}

    def _step_now(self) -> float:
        """Round annealing: step_cost is amplified by (1+urgency) as the game progresses.

        p = elapsed rounds / (expected rounds - 1), clipped to [0,1]. The closer to the end, the
        more expensive "one more round" is, used to force out a breakthrough move. Noise is not
        annealed here (noise0 is always 0 and has been removed).
        """
        r = float(getattr(self.belief, "steps", 0) or 0)
        p = min(1.0, max(0.0, r / max(self.round_total - 1, 1)))
        return self.step_cost * (1.0 + self.urgency * p)

    # ── cycle detection (prevents local deadlock directly, more precise than global randomness) ──
    #
    # The measured deadlock happens at (1,1): both sides pick the cost=0 "防御/跳", so the qi
    # never changes and the state repeats exactly. Global noise can break it, but at the cost of
    # randomizing away correct moves too (measured: at (0,0) 吐气 is the theorem-level optimum,
    # yet noise polluted it down to 82%).
    #
    # The right way is to deviate **only when a cycle is detected**: exclude the moves "already
    # used at the same state in the previous cycle" and prefer the hand that changes the qi.
    # That leaves the policy completely unchanged in normal play and only acts once it really
    # starts going in circles.
    def _detect_cycle(self, max_period: int = 5) -> int:
        """Return the cycle length of the recent sequence; 0 if there is no cycle."""
        h = self._hist
        n = len(h)
        for p in range(1, max_period + 1):
            if n >= 2 * p and h[-p:] == h[-2 * p:-p]:
                return p
        return 0

    def _loop_break(self, own: int, opp: int, legal: List[str],
                    base: Dict[str, float]) -> Optional[str]:
        """If stuck in a cycle, return a move that breaks the deadlock; otherwise None."""
        if not self.anti_loop:
            return None
        p = self._detect_cycle()
        if p <= 0:
            return None
        used = {m for (s, m) in self._hist[-p:] if s == (own, opp)}
        alt = [m for m in legal if m not in used]
        if not alt:
            # every move at this state has been used in the cycle -> switch to moves that "change the qi"
            alt = [m for m in legal if next_qi(own, m) != own]
        if not alt:
            return None
        # When breaking a cycle, choose between "risk it (change the qi)" and "play safe" with
        # probability loop_risk: always risking gets eaten in order by a script with a "fixed
        # second move" (measured: a 2-move pattern 5/25 -> 20/10).
        progress = [m for m in alt if next_qi(own, m) != own]
        safe = [m for m in alt if next_qi(own, m) == own]
        if progress and safe:
            pool = progress if self.rng.random() < self.loop_risk else safe
        else:
            pool = progress or safe or alt
        return max(pool, key=lambda m: base.get(m, 0.0))

    def act(self, own, opp):
        # Opening: sample from the opening book only at the true start state
        # (both sides at their starting qi), so the first move is random and every
        # move stays reachable. Do not just check steps==0 -- if the first round
        # happens at (0,0) (no-qi mode) or in an anomalous state, applying the (3,3)
        # opening distribution would force 防御 into a 0-qi position (measured: 吐气
        # is the only optimum there).
        if (self.opening_book is not None and getattr(self.belief, "steps", 0) == 0
                and own == self._start_qi and opp == self._start_qi):
            legal = get_valid_moves(own, mode=self.mode)
            odist = self.opening_book.dist(legal, opp_open=self.opp_opening_pred())
            m = sample_policy(odist, self.rng) if odist else None
            if m is not None:
                self._last_opening = m
                self._hist.append(((own, opp), m))
                self.last_info = {"state": (own, opp), "dist": odist,
                                  "move": m, "opening": True}
                return m
        step = self._step_now()
        legal = get_valid_moves(own, mode=self.mode)
        chan = self._channel_policies()
        opp_pol = None
        if chan is not None:
            # channels available: price by channel disagreement (equivalent to the old implementation when κ=0, see the identity in br_channels)
            pols, wts = chan
            br = solve_channel_br(
                self.mode, pols, weights=wts, kappa=self.channel_kappa,
                gamma=self.gamma, max_sweeps=self.br_sweeps, tol=1e-5,
                step_cost=step, tables=self.T,
                zero_penalty=self.zero_penalty)
        else:
            opp_pol = self._opp_policy_from_belief()
            br = solve_best_response(self.mode, opp_pol, gamma=self.gamma,
                                     max_sweeps=self.br_sweeps, tol=1e-5,
                                     step_cost=step, tables=self.T,
                                     zero_penalty=self.zero_penalty)
        base = br.policy.get((own, opp)) or {m: 1.0 / len(legal) for m in legal}
        dist = apply_settings(base, legal, self.settings)
        # cycle detection: deviate only once it really starts going in circles (no interference in normal play)
        forced = self._loop_break(own, opp, legal, dist)
        m = forced if forced is not None else sample_policy(dist, self.rng)
        self._hist.append(((own, opp), m))
        if len(self._hist) > 24:
            self._hist.pop(0)
        info = {"state": (own, opp), "dist": dist, "move": m,
                "opening": False, "loop_break": forced is not None,
                "step_cost": step, "br": br, "opp_policy": opp_pol,
                "kappa": self.channel_kappa}
        if chan is not None:
            # per-channel Q and the disagreement amount: quantitatively track "how much the channels disagree and where the disagreement is spent"
            info.update({
                "channel_w": dict(br.weights),
                "q_mean": br.q_mean.get((own, opp), {}),
                "q_risk": br.q_risk.get((own, opp), {}),
                "q_channels": {c: dict(t.get((own, opp), {}))
                               for c, t in br.q_channels.items()},
                "spread": br.spread(own, opp),
                "flip": br.flip(own, opp),
            })
        self.last_info = info
        return m

    def _channel_policies(self):
        """When a channel model is available return (per-channel policies, channel weights); otherwise None (take the legacy single-model path)."""
        tm = self.type_model
        fn = getattr(tm, "channel_policies", None)
        if not callable(fn):
            return None
        return fn(self._all, last_own=self.belief.last_own)

    def observe(self, own, opp, own_move, opp_move):
        # Order matters: first let the opponent model score each channel **before updating**
        # (the mixture model needs the predictive likelihood), then update the hand-written
        # belief. The reverse would let the hand channel score itself with "the move just seen".
        if self.type_model is not None:
            self.type_model.observe(own, opp, own_move, opp_move)
        self.belief.observe(own_move, opp_move)

    def reset(self):
        # cross-game memory: with persist=True the belief is kept; the layer above decides per game whether to clear it
        self._last_opening = None
        self._hist = []
        self.last_info = None
        if self.type_model is not None:
            self.type_model.reset()
        if not self.persist:
            self.belief.reset()


def _seed_agent(agent, seed: int) -> None:
    """Fix the random stream of each game; compatible with wrapper objects such as CouragePlayer."""
    target = getattr(agent, "agent", agent)
    if hasattr(target, "rng"):
        target.rng = random.Random(seed)


def run_duel(ai: Agent, opp: Agent, mode: int = MODE_STANDARD,
             games: int = 200, cap: int = 99,
             rng: Optional[random.Random] = None,
             seed: Optional[int] = None,
             reset_per_game: bool = True,
             recorder=None, opp_label: str = "?") -> Dict[str, object]:
    """Run many games. reset_per_game=False enables cross-game memory (the AI belief is not cleared).
    If recorder is provided (with .log(**rec)), the full sequence of both sides is written to disk each game.

    Determinism: given seed (or rng), each game seeds the AI and the opponent with separate,
    reproducible random streams; so reruns of the same config match game by game, which also
    makes paired evaluation of N models easy. cap=99 is only a fallback (against infinite loops),
    not the product settlement round limit.
    """
    game_rng = random.Random(seed) if seed is not None else rng
    wins = losses = timeouts = 0
    rounds: List[int] = []
    results: List[int] = []
    game_seeds: List[int] = []
    for g in range(games):
        opp.reset()
        if reset_per_game:
            ai.reset()
        if game_rng is not None:
            gs = game_rng.randrange(1 << 30)
            game_seeds.append(gs)
            _seed_agent(ai, gs * 2 + 1)
            _seed_agent(opp, gs * 2 + 2)
        qa = qp = 3
        result = 0
        ai_seq: List[str] = []
        opp_seq: List[str] = []
        qi_seq: List[list] = []
        for rnd in range(1, cap + 1):
            a = ai.act(qa, qp)
            b = opp.act(qp, qa)
            ai_seq.append(a)
            opp_seq.append(b)
            qi_seq.append([qa, qp])
            w = judge(a, b)
            ai.observe(qa, qp, a, b)
            opp.observe(qp, qa, b, a)
            if w != 0:
                result = w
                rounds.append(rnd)
                break
            qa = next_qi(qa, a)
            qp = next_qi(qp, b)
        else:
            result = 0
            rounds.append(cap)
        results.append(result)
        if recorder is not None:
            rec = dict(game=g, opp=opp_label, mode=mode, result=result,
                       rounds=rounds[-1], ai_seq=ai_seq, opp_seq=opp_seq,
                       qi_seq=qi_seq)
            if game_seeds:
                rec["seed"] = game_seeds[-1]
            recorder.log(**rec)
        if result == 1:
            wins += 1
        elif result == -1:
            losses += 1
        else:
            timeouts += 1
    return {"wins": wins, "losses": losses, "timeouts": timeouts,
            "rounds": rounds, "results": results, "games": games,
            "seeds": game_seeds, "cap": cap}
