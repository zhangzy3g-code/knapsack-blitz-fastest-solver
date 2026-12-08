"""Exact 0/1 knapsack solver (Python 3.13, standard library only).

Reads the batch of cases from the single file in /input and writes one
answer per case to the matching file in /output.

Every case is guaranteed to meet at least one of four bounds, and the
solver picks, case by case, a method that is fast under one of them:

* every usable item fits        -> the answer is the total value;
* n * capacity is small          -> DP over capacities;
* n * total value is small       -> DP over values;
* n <= 30                        -> meet in the middle.

Both DPs update a whole row per item with two slice passes (a C-speed
map/add, then a compare comprehension), which keeps the inner loop
fast; meet in the middle prunes both halves to their Pareto frontiers
and combines them in a single sweep.
"""

import os
from itertools import repeat
from operator import add


def _dp_cap(ws, vs, cap):
    """Max value with total weight at most cap; ws[i] <= cap for all i."""
    dp = [0] * (cap + 1)
    top = cap + 1
    for w, v in zip(ws, vs):
        src = list(map(add, dp[:top - w], repeat(v)))
        dp[w:] = [a if a >= s else s for a, s in zip(dp[w:], src)]
    return dp[cap]


def _dp_val(ws, vs, cap, tv):
    """Max total value whose min total weight is at most cap."""
    inf = 1 << 62
    dp = [inf] * (tv + 1)
    dp[0] = 0
    top = tv + 1
    for w, v in zip(ws, vs):
        src = list(map(add, dp[:top - v], repeat(w)))
        dp[v:] = [a if a <= s else s for a, s in zip(dp[v:], src)]
    for c in range(tv, 0, -1):
        if dp[c] <= cap:
            return c
    return 0


def _frontier(ws, vs):
    """Pareto frontier of all subset sums of (ws, vs): two parallel
    lists, weights ascending and values strictly increasing, so the
    last entry with weight at most x carries the best value for x."""
    sw = [0]
    sv = [0]
    for w, v in zip(ws, vs):
        sw += [x + w for x in sw]
        sv += [x + v for x in sv]
    pw = []
    pv = []
    best = -1
    for w, v in sorted(zip(sw, sv)):
        if v > best:
            pw.append(w)
            pv.append(v)
            best = v
    return pw, pv


def _mitm(ws, vs, cap):
    """Meet in the middle; exact for n <= 30 or so. Both halves are
    pruned to their Pareto frontiers, then combined in one sweep:
    as the first half's weight grows, the room left shrinks, so the
    best partner in the second half only moves backwards."""
    n = len(ws)
    half = n // 2
    aw, av = _frontier(ws[:half], vs[:half])
    bw, bv = _frontier(ws[half:], vs[half:])
    ans = 0
    j = len(bw) - 1
    for i in range(len(aw)):
        room = cap - aw[i]
        if room < 0:
            break
        while bw[j] > room:
            j -= 1
        t = av[i] + bv[j]
        if t > ans:
            ans = t
    return ans


def _solve(cap, flat):
    """flat is [w0, v0, w1, v1, ...] for one case; returns the optimum."""
    ws = []
    vs = []
    tw = 0
    tv = 0
    base = 0
    for i in range(0, len(flat), 2):
        w = flat[i]
        v = flat[i + 1]
        if v <= 0 or w > cap:
            continue
        if w == 0:
            base += v
            continue
        ws.append(w)
        vs.append(v)
        tw += w
        tv += v
    n = len(ws)
    if n == 0:
        return base
    if tw <= cap:
        return base + tv
    eff = cap if cap < tw else tw
    cost_cap = n * eff
    cost_val = n * tv
    cheaper = cost_cap if cost_cap < cost_val else cost_val
    if n <= 30 and (1 << (n // 2 + 1)) * (n + 16) < cheaper:
        return base + _mitm(ws, vs, cap)
    if cost_cap <= cost_val:
        return base + _dp_cap(ws, vs, eff)
    return base + _dp_val(ws, vs, cap, tv)


def main():
    name = ""
    for entry in os.listdir("/input"):
        if entry.endswith(".in"):
            name = entry
            break
    with open("/input/" + name, "rb") as f:
        a = list(map(int, f.read().split()))
    total = a[0]
    p = 1
    out = []
    append = out.append
    for _ in range(total):
        n = a[p]
        cap = a[p + 1]
        p += 2
        e = p + 2 * n
        append(str(_solve(cap, a[p:e])))
        p = e
    os.makedirs("/output", exist_ok=True)
    with open("/output/" + name[:-3] + ".out", "w") as f:
        f.write("\n".join(out))
        f.write("\n")


if __name__ == "__main__":
    main()
