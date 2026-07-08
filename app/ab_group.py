"""
Shared A/B group assignment logic. Previously this hashing logic lived only
inside recommender_service.py and was computed fresh on every recommendation
request - but the User.ab_group column (shown in the Data & Seeding sample
list) was never actually populated with it, defaulting to "control" for
every user regardless of their real assignment. This module is the single
source of truth, used both at seed time (to populate the display-friendly
column) and at request time (for actual recommendation weighting) so the
two never disagree again.
"""
import hashlib


def compute_ab_group(user_id: str) -> str:
    """Deterministic hash-based assignment so the same user always lands in
    the same group across requests and across the seeded display column."""
    bucket = int(hashlib.md5(user_id.encode()).hexdigest(), 16) % 100
    return "treatment" if bucket < 50 else "control"
