"""Tiny generic string-distance helper, shared by chequebook.py and
passbook.py's typo-tolerant trigger detection.

Unlike the regex PATTERNS elsewhere in this package (which are
deliberately duplicated per-file so one flow's wording can diverge
from another's without side effects), this is pure string math with
no banking/routing decision baked into it - the same category as
utils/ids.py or utils/logger.py, which this package already imports
directly. Nothing here decides what a typo means; it only measures
how close two strings are.
"""
from __future__ import annotations


def levenshtein(a: str, b: str) -> int:
    """Classic edit distance (insert/delete/substitute, cost 1 each)."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * lb
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[lb]


def closest_distance(token: str, targets: tuple[str, ...]) -> int:
    return min(levenshtein(token, t) for t in targets)
