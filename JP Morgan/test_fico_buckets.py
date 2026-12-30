import csv
import itertools
import random
from pathlib import Path

import pytest

from fico_buckets import fico_buckets, log_likelihood

DATA = Path(__file__).with_name("Task 3 and 4_Loan_Data.csv")


def load():
    with DATA.open() as handle:
        rows = list(csv.DictReader(handle))
    return [int(r["fico_score"]) for r in rows], [int(r["default"]) for r in rows]


def test_ratings_on_the_loan_data_keep_both_rules():
    scores, defaults = load()
    groups = fico_buckets(scores, defaults, num_buckets=10, min_size=100)

    assert [g["rating"] for g in groups] == list(range(10, 0, -1))
    assert all(g["count"] >= 100 for g in groups)
    rates = [g["defaults"] / g["count"] for g in groups]
    assert all(a > b for a, b in zip(rates, rates[1:]))


def test_every_borrower_is_in_exactly_one_group():
    scores, defaults = load()
    groups = fico_buckets(scores, defaults)

    assert all(b["low"] == a["high"] + 1 for a, b in zip(groups, groups[1:]))
    for group in groups:
        inside = sum(group["low"] <= s <= group["high"] for s in scores)
        assert inside == group["count"]
    assert sum(g["count"] for g in groups) == len(scores)


def brute_force(scores, defaults, buckets, min_size):
    values = sorted(set(scores))
    best = None
    for cuts in itertools.combinations(range(1, len(values)), buckets - 1):
        edges = [0, *cuts, len(values)]
        total, last_rate = 0.0, 2.0
        for a, b in zip(edges, edges[1:]):
            inside = [d for s, d in zip(scores, defaults) if s in values[a:b]]
            n, k = len(inside), sum(inside)
            if n < min_size or k / n >= last_rate:
                break
            total, last_rate = total + log_likelihood(n, k), k / n
        else:
            best = total if best is None else max(best, total)
    return best


def test_matches_trying_every_grouping_on_small_random_data():
    rng = random.Random(0)
    solved = 0
    for _ in range(200):
        scores = [rng.randint(1, 8) for _ in range(40)]
        defaults = [int(rng.random() < 1 - s / 9) for s in scores]
        expected = brute_force(scores, defaults, 3, 5)
        if expected is None:
            with pytest.raises(ValueError):
                fico_buckets(scores, defaults, 3, 5)
            continue
        groups = fico_buckets(scores, defaults, 3, 5)
        total = sum(log_likelihood(g["count"], g["defaults"]) for g in groups)
        assert total == pytest.approx(expected)
        solved += 1
    assert solved > 100
