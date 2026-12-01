"""Pairwise (covering array) test case generation.

Given factors (each a list of levels) and a constraint on combinations, builds a
small set of cases such that every pair of levels of two different factors that
the constraint allows appears together in at least one case. Exhaustive testing
of all combinations is out of reach (hundreds of thousands of cases), but bugs
come from interactions of few factors: every input bug found so far needed two
conditions at once, each one alone already tested.

Greedy and deterministic (the same factors give the same cases), in the spirit
of the IPOG family of algorithms.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping
from itertools import combinations
from typing import Any

Case = dict[str, Any]
Pair = tuple[tuple[str, int], tuple[str, int]]


def case_pairs(case: Case) -> set[Pair]:
    # The generators retain the factor's level objects, including NaNs and
    # values that compare equal despite being distinct levels (e.g. 1 and 1.0).
    return {((a, id(case[a])), (b, id(case[b]))) for a, b in combinations(sorted(case), 2)}


def add_uncovered_pairs(cases: list[Case], pairwise: list[Case]) -> list[Case]:
    covered = {pair for case in cases for pair in case_pairs(case)}
    for case in pairwise:
        pairs = case_pairs(case)
        if pairs - covered:
            cases.append(case)
            covered.update(pairs)
    return cases


def assert_pair_coverage(
    cases: list[Case],
    factors: Mapping[str, list[Any]],
    allowed: Callable[[str, Any, str, Any], bool],
) -> None:
    covered = {pair for case in cases for pair in case_pairs(case)}
    missing = [
        (a, x, b, y)
        for a, b in combinations(sorted(factors), 2)
        for x in factors[a]
        for y in factors[b]
        if allowed(a, x, b, y) and ((a, id(x)), (b, id(y))) not in covered
    ]
    assert not missing, missing


def covering_cases(
    factors: Mapping[str, list[Any]],
    allowed: Callable[[str, Any, str, Any], bool],
) -> tuple[list[Case], list[Pair]]:
    """Cases covering every allowed pair, and the allowed pairs no case can hold.

    ``allowed(f1, level1, f2, level2)`` says whether two levels may appear in
    the same case; a case is valid when all its pairs are allowed.
    """
    names = sorted(factors, key=lambda f: -len(factors[f]))
    levels = {f: list(factors[f]) for f in names}

    def ok(f1: str, i1: int, f2: str, i2: int) -> bool:
        return allowed(f1, levels[f1][i1], f2, levels[f2][i2])

    def key(f1: str, i1: int, f2: str, i2: int) -> Pair:
        a, b = (f1, i1), (f2, i2)
        return (a, b) if names.index(f1) < names.index(f2) else (b, a)

    uncovered: set[Pair] = {
        key(f1, i1, f2, i2)
        for f1, f2 in combinations(names, 2)
        for i1 in range(len(levels[f1]))
        for i2 in range(len(levels[f2]))
        if ok(f1, i1, f2, i2)
    }
    cases: list[dict[str, int]] = []
    impossible: list[Pair] = []
    while uncovered:
        (f1, i1), (f2, i2) = min(uncovered)
        case = {f1: i1, f2: i2}
        for f in names:
            if f in case:
                continue
            best, best_gain = None, -1
            for i in range(len(levels[f])):
                if not all(ok(f, i, g, j) for g, j in case.items()):
                    continue
                gain = sum(key(f, i, g, j) in uncovered for g, j in case.items())
                if gain > best_gain:
                    best, best_gain = i, gain
            if best is None:
                break
            case[f] = best
        if len(case) < len(names):
            impossible.append(min(uncovered))
            uncovered.discard(min(uncovered))
            continue
        cases.append(case)
        uncovered -= {key(a, case[a], b, case[b]) for a, b in combinations(names, 2)}
    return [{f: levels[f][i] for f, i in c.items()} for c in cases], impossible


def level_id(level: Any) -> str:
    """A short readable id for a level (for pytest parameter ids)."""
    if isinstance(level, Hashable) and isinstance(level, (str, int, float, bool)):
        return repr(level)
    return getattr(level, "name", None) or type(level).__name__
