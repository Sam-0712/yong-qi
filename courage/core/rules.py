"""
Core game rules (pure functions, stateless).

Migrated from src/game.py. The only semantic fix over the old version:
  legal moves are filtered by mode -- mode=0 excludes 无气拨, only mode=1 includes it.
The old implementation treated 无气拨 (cost=0) as legal unconditionally, which
polluted standard-mode training.
"""

from typing import Tuple, List, Dict, Union

MOVES: List[str] = [
    "吐气",
    "馒头",
    "双馒",
    "雷切",
    "螺旋环",
    "咏春",
    "防御",
    "跳",
    "无气拨",
]

MOVES_ATTR: Dict[str, List[int]] = {
    "吐气":   [0, 0, 0],
    "馒头":   [1, 1, 1],
    "双馒":   [2, 2, 2],
    "雷切":   [3, 3, 3],
    "螺旋环": [4, 4, 4],
    "咏春":   [5, 5, 5],
    "防御":   [0, 0, 3],
    "跳":     [0, 0, 0],
    "无气拨": [0, 0, 0],  # only usable in no-qi mode; attack/defense are both 0.5 (special-cased)
}

HIT_JUMP: set = {"雷切", "咏春"}
MAX_QI: int = 5

# Move categories: **style** (overall attack/defense preference) and the factor /
# context features both use this single table. This table used to be scattered across
# belief.py (CATEGORIES), policy/opening.py (_CAT_OF) and web/engine.js -- a textbook
# case of "one concept, many copies" -- so it was unified in the rules layer.
MOVE_CATEGORY: Dict[str, str] = {
    "馒头": "attack", "双馒": "attack", "雷切": "attack",
    "螺旋环": "heavy", "咏春": "heavy",
    "防御": "defense", "跳": "dodge", "吐气": "exhale", "无气拨": "noqi",
}
CATEGORY_NAMES: List[str] = ["attack", "heavy", "defense", "dodge", "exhale", "noqi"]
MOVE_TO_IDX: Dict[str, int] = {m: i + 1 for i, m in enumerate(MOVES)}
IDX_TO_MOVE: Dict[int, str] = {i + 1: m for i, m in enumerate(MOVES)}


def get_valid_moves(qi: int, last_move_idx: int = 0, *, mode: int = 0) -> List[str]:
    """Legal moves at the current qi.

    mode=0: standard mode, excludes 无气拨.
    mode=1: no-qi mode, includes 无气拨.

    Note: last_move_idx is kept only for signature compatibility; the rules do not
    use it (memoryless).
    """
    valid = []
    for name, attr in MOVES_ATTR.items():
        if name == "无气拨" and mode == 0:
            continue
        if attr[0] <= qi:
            valid.append(name)
    return valid


State = Tuple[int, int, int, int, int]
Outcome = Union[State, Tuple[str, int]]


def judge(m1: str, m2: str) -> int:
    a1, a2 = MOVES_ATTR[m1], MOVES_ATTR[m2]

    # Special case: 无气拨
    # 无气拨 has attack/defense both 0.5, with special rules:
    #   wins: 吐气
    #   ties: 防御, 跳, 无气拨
    #   loses: 馒头, 双馒, 雷切, 螺旋环, 咏春, rebound
    if m1 == "无气拨":
        if m2 == "吐气":
            return 1   # 无气拨 beats 吐气
        elif m2 in ("防御", "跳", "无气拨"):
            return 0   # tie
        else:
            return -1  # loses to attack moves
    if m2 == "无气拨":
        if m1 == "吐气":
            return -1  # 吐气 loses to 无气拨
        elif m1 in ("防御", "跳"):
            return 0   # tie
        else:
            return 1   # attack moves beat 无气拨

    win1 = False
    if a1[1] > 0:
        if m2 == "跳":
            if m1 in HIT_JUMP:
                win1 = True
        elif a1[1] > a2[2]:
            win1 = True

    win2 = False
    if a2[1] > 0:
        if m1 == "跳":
            if m2 in HIT_JUMP:
                win2 = True
        elif a2[1] > a1[2]:
            win2 = True

    if win1 and not win2:
        return 1
    if win2 and not win1:
        return -1
    return 0


def next_qi(qi: int, move: str) -> int:
    """One-sided qi transition (no win/loss resolution). 吐气 restores 1 qi; the rest deduct their cost."""
    cost = MOVES_ATTR[move][0]
    gain = 1 if move == "吐气" else 0
    return max(0, min(qi - cost + gain, MAX_QI))


def transition(state: State, m_ai: str, m_pl: str) -> Outcome:
    qi_ai, qi_pl, last_ai, last_pl, rnd = state
    winner = judge(m_ai, m_pl)
    if winner != 0:
        return ('terminal', winner)

    qa = next_qi(qi_ai, m_ai)
    qp = next_qi(qi_pl, m_pl)
    return (qa, qp, MOVE_TO_IDX[m_ai], MOVE_TO_IDX[m_pl], rnd + 1)
