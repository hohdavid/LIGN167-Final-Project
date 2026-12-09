"""Python port of the seeded ordering in src/html_templates/common.js.

The rating tool decides each rater's item order in the browser. Porting the
same algorithm here lets merge_ratings.py recompute the order a submission
*should* have (from the rater's name) and flag any mismatch. tests/ checks
that the two implementations agree bit for bit.
"""
from __future__ import annotations

M32 = 0xFFFFFFFF


def normalize_name(name: str) -> str:
    return " ".join(str(name).split()).lower()


def fnv1a32(s: str) -> int:
    h = 0x811C9DC5
    for b in s.encode("utf-8"):
        h ^= b
        h = (h * 0x01000193) & M32
    return h


def _imul(a: int, b: int) -> int:
    return (a * b) & M32


def mulberry32(seed: int):
    state = seed & M32

    def rng() -> float:
        nonlocal state
        state = (state + 0x6D2B79F5) & M32
        t = state
        t = _imul(t ^ (t >> 15), t | 1)
        t = (t ^ ((t + _imul(t ^ (t >> 7), t | 61)) & M32)) & M32
        return ((t ^ (t >> 14)) & M32) / 4294967296

    return rng


def seeded_shuffle(items: list, rng) -> list:
    a = list(items)
    for i in range(len(a) - 1, 0, -1):
        j = int(rng() * (i + 1))
        a[i], a[j] = a[j], a[i]
    return a


def person_seed(name: str, salt: str) -> int:
    return fnv1a32(normalize_name(name) + "|" + salt)


def build_rating_sequence(ids: list[str], seed: int, n_repeats: int, min_gap: int) -> list[tuple[str, int]]:
    """Return [(item_id, is_repeat)], identical to buildRatingSequence() in common.js."""
    rng = mulberry32(seed)
    base = seeded_shuffle(ids, rng)
    n = len(base)
    eligible = list(range(n - min_gap))
    chosen = seeded_shuffle(eligible, rng)[:n_repeats]
    inserts = []
    for p in chosen:
        lo = p + min_gap
        q = lo + int(rng() * (n - lo + 1))
        inserts.append((p, q))
    seq = []
    for i in range(n + 1):
        for p, q in inserts:
            if q == i:
                seq.append((base[p], 1))
        if i < n:
            seq.append((base[i], 0))
    return seq


RATE_SALT = "ambig-rate-v1"
TYPES_SALT = "ambig-types-v1"
