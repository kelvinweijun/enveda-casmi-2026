"""Restore independently corroborated candidates displaced by virtual-product ranking."""
from .scoring_identity import connectivity


def move_main_first(anchor, previous, main_leaders):
    current = list(anchor)
    if not previous or not main_leaders:
        return current, False
    challenger = previous[0]
    key = connectivity(challenger)
    if not key or key == connectivity(current[0]) or key not in {connectivity(s) for s in main_leaders}:
        return current, False
    return [challenger] + [s for s in current if connectivity(s)!=key][:24], True


def restore_supported(anchor, previous, challenger):
    """Move a side-chain leader to rank two when it previously had a higher rank in the top eight."""
    answer = list(anchor)
    if not challenger:
        return answer, False
    winner = connectivity(challenger)
    old = [connectivity(s) for s in previous[:8]]
    retained = [connectivity(s) for s in answer]
    if not winner or winner not in old or winner not in retained:
        return answer, False
    original_rank = retained.index(winner)
    if original_rank < 2 or old.index(winner) >= original_rank:
        return answer, False
    answer.insert(1, answer.pop(original_rank))
    return answer, True
