"""Find the models nothing else beats, and pick the cheapest one that is good enough."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Point:
    name: str
    accuracy: float
    co2_g: float


def frontier(points: list[Point]) -> list[str]:
    """Names of the points that no other point beats on both accuracy and CO2.

    A point is dominated when another one is at least as accurate and at most as
    costly, and strictly better on at least one of the two.
    """
    keep = []
    for p in points:
        dominated = any(
            q is not p
            and q.accuracy >= p.accuracy
            and q.co2_g <= p.co2_g
            and (q.accuracy > p.accuracy or q.co2_g < p.co2_g)
            for q in points
        )
        if not dominated:
            keep.append(p.name)
    return keep


def pick(points: list[Point], min_accuracy: float) -> Point | None:
    """Lowest-CO2 point that reaches `min_accuracy`, or None if none does."""
    good = [p for p in points if p.accuracy >= min_accuracy]
    if not good:
        return None
    return min(good, key=lambda p: (p.co2_g, -p.accuracy, p.name))
