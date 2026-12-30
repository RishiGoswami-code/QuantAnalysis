"""Group FICO scores into ratings, best group of borrowers = rating 1.

The groups maximise the log-likelihood of the observed defaults, subject to:
  * every group holds at least `min_size` borrowers, and
  * the default rate falls strictly from each group to the next as scores rise.
"""
import math
from bisect import bisect_left


def log_likelihood(n, k):
    """Log-likelihood of k defaults among n borrowers at their own default rate."""
    if k <= 0 or k >= n:
        return 0.0
    p = k / n
    return k * math.log(p) + (n - k) * math.log(1 - p)


def fico_buckets(scores, defaults, num_buckets=10, min_size=100):
    """Return a list of dicts, lowest scores first, with keys
    low, high (both inclusive), count, defaults and rating.

    Raises ValueError if no grouping satisfies both rules.
    """
    totals = {}
    for score, default in zip(scores, defaults):
        n, k = totals.get(int(score), (0, 0))
        totals[int(score)] = (n + 1, k + int(default))
    values = sorted(totals)
    m = len(values)

    # Running totals, so any run of scores i..j can be counted in one step.
    cum_n, cum_k = [0], [0]
    for value in values:
        cum_n.append(cum_n[-1] + totals[value][0])
        cum_k.append(cum_k[-1] + totals[value][1])

    def count(i, j):
        return cum_n[j + 1] - cum_n[i], cum_k[j + 1] - cum_k[i]

    # layer[(i, j)] = (best total, previous start), where (i, j) is the last group.
    first = {}
    for j in range(m):
        n, k = count(0, j)
        if n >= min_size:
            first[(0, j)] = (log_likelihood(n, k), None)
    layers = [first]

    for _ in range(1, num_buckets):
        ending_at = {}
        for (h, end), (total, _prev) in layers[-1].items():
            n, k = count(h, end)
            ending_at.setdefault(end, []).append((k / n, total, h))

        layer = {}
        for end, previous in ending_at.items():
            i = end + 1
            previous.sort(key=lambda item: -item[0])   # highest default rate first
            negated = [-rate for rate, _total, _h in previous]
            best = []                                   # best[x]: best of previous[:x+1]
            for _rate, total, h in previous:
                best.append(max(best[-1], (total, h)) if best else (total, h))
            for j in range(i, m):
                n, k = count(i, j)
                if n < min_size:
                    continue
                # How many previous groups have a strictly higher default rate.
                allowed = bisect_left(negated, -k / n)
                if allowed:
                    total, h = best[allowed - 1]
                    layer[(i, j)] = (total + log_likelihood(n, k), h)
        layers.append(layer)

    finishing = [(total, i) for (i, j), (total, _) in layers[-1].items() if j == m - 1]
    if not finishing:
        raise ValueError("no grouping satisfies min_size and the ordering rule")

    i, j = max(finishing)[1], m - 1
    groups = []
    for layer in reversed(layers):
        n, k = count(i, j)
        groups.append((i, j, n, k))
        previous_start = layer[(i, j)][1]
        if previous_start is not None:
            i, j = previous_start, i - 1
    groups.reverse()

    result = []
    for position, (i, j, n, k) in enumerate(groups):
        # A group runs up to the score just below the next group, so no score is left out.
        high = values[j + 1] - 1 if j + 1 < m else values[j]
        result.append({"low": values[i], "high": high, "count": n, "defaults": k,
                       "rating": num_buckets - position})
    return result
