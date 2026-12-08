"""Exact 0/1 knapsack solver (Python 3.13, standard library only).

Reads the batch of cases from the single file in /input and writes one
answer per case to the matching file in /output.

Every case is guaranteed to meet at least one of four bounds, and the
solver picks, case by case, the cheapest exact method it knows:

* every usable item fits        -> the answer is the total value;
* n * capacity is small          -> DP over capacities;
* n * total value is small       -> DP over values;
* n <= 30                        -> meet in the middle.

The two DPs run in two interchangeable engines.  The list engine
updates a whole row per item with two slice passes (a C-speed map/add,
then a compare comprehension).  The packed engine stores the whole DP
row in a single Python int -- one fixed-width field per cell, plus a
guard bit -- so a row update is a handful of C-speed bigint ops
(shift, add, and a SWAR per-cell max/min).  Meet in the middle prunes
subsets heavier than the capacity while generating them and, while
that pays, Pareto-prunes the partial subset lists as it goes; both
halves end as Pareto frontiers and combine in a single sweep.
"""

import os
from itertools import repeat
from operator import add


# ---------------------------------------------------------------- list DP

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


# -------------------------------------------------------------- packed DP
# A DP row is packed into one int: cell j occupies bits [j*B, (j+1)*B),
# values stay below 2^(B-1), and bit B-1 of each cell is a guard bit.
# Adding a constant to every cell is one bigint add of const * repunit;
# the per-cell max/min uses the guard bits to decide, per cell, which
# side wins, all in C-speed bigint ops.

def _repunit(cells, B):
    """Int with a 1 in the low bit of each of `cells` fields of width B."""
    return ((1 << (B * cells)) - 1) // ((1 << B) - 1)


def _dp_cap_packed(ws, vs, eff, tv):
    """Max value with total weight at most eff (packed engine)."""
    cells = eff + 1
    B = tv.bit_length() + 2        # cell sums stay < 2^(B-1): max is 2*tv
    P = _repunit(cells, B)
    G = P << (B - 1)
    mask = (1 << (B * cells)) - 1
    sh = B - 1
    dp = 0
    for w, v in zip(ws, vs):
        cand = ((dp + v * P) << (w * B)) & mask
        s = ((dp | G) - cand) & G
        sel = (s - (s >> sh)) | s
        dp = (dp & sel) | (cand & (mask ^ sel))
    return (dp >> (eff * B)) & ((1 << B) - 1)


def _dp_val_packed(ws, vs, cap, tv, tw):
    """Max total value whose min total weight is at most cap (packed)."""
    cells = tv + 1
    B = tw.bit_length() + 3        # INF + w stays < 2^(B-1)
    INF = 1 << (tw.bit_length() + 1)
    P = _repunit(cells, B)
    G = P << (B - 1)
    mask = (1 << (B * cells)) - 1
    sh = B - 1
    infp = INF * P
    dp = infp - INF                # cell 0 = 0, the rest INF
    fill = {}
    for w, v in zip(ws, vs):
        # cells shifted in from below must read INF, not 0; the fill
        # pattern depends only on v, so cache it per distinct value
        low = fill.get(v)
        if low is None:
            low = fill[v] = infp & ((1 << (v * B)) - 1)
        cand = (((dp + w * P) << (v * B)) & mask) | low
        s = ((cand | G) - dp) & G
        sel = (s - (s >> sh)) | s
        dp = (dp & sel) | (cand & (mask ^ sel))
    # largest c with dp[c] <= cap; real cells are <= tw and INF > tw, so
    # comparing against min(cap, tw) is equivalent and cannot overflow.
    capx = cap if cap < tw else tw
    sel = ((capx * P | G) - dp) & G
    if not sel:
        return 0
    return (sel.bit_length() - 1 - sh) // B


# ------------------------------------------------------------------ MITM

def _pareto(sw, sv):
    """Pareto frontier of parallel weight/value lists: weights
    ascending, values strictly increasing."""
    pw = []
    pv = []
    best = -1
    for w, v in sorted(zip(sw, sv)):
        if v > best:
            pw.append(w)
            pv.append(v)
            best = v
    return pw, pv


def _frontier(ws, vs, cap):
    """Pareto frontier of the subset sums of (ws, vs) with weight at
    most cap.  Subsets heavier than cap are pruned while generating
    (weights are positive, so their supersets are heavier still).
    While it pays -- the pruned list is much shorter than the raw one
    -- the partial lists are Pareto-pruned as they grow, which keeps
    generation near frontier size instead of 2^k; if a prune barely
    shrinks the list (densely correlated items), pruning stops and
    generation runs raw to the final prune."""
    sw = [0]
    sv = [0]
    prune = True
    for w, v in zip(ws, vs):
        lim = cap - w
        ew = [x + w for x in sw if x <= lim]
        ev = [y + v for x, y in zip(sw, sv) if x <= lim]
        sw += ew
        sv += ev
        if prune and len(sw) >= 1024:
            pw, pv = _pareto(sw, sv)
            if len(pw) * 4 <= len(sw) * 3:
                sw, sv = pw, pv
            else:
                prune = False
    return _pareto(sw, sv)


def _mitm(ws, vs, cap):
    """Meet in the middle; exact for n <= 30 or so. Both halves are
    pruned to their Pareto frontiers, then combined in one sweep:
    as the first half's weight grows, the room left shrinks, so the
    best partner in the second half only moves backwards."""
    n = len(ws)
    half = n // 2
    aw, av = _frontier(ws[:half], vs[:half], cap)
    bw, bv = _frontier(ws[half:], vs[half:], cap)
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


# --------------------------------------------------------------- dispatch

_PACK_MAX_BITS = 1 << 25           # packed rows are at most ~4 MB ints


def _solve(cap, flat):
    """flat is [w0, v0, w1, v1, ...] for one case; returns the optimum."""
    ws = []
    vs = []
    tw = 0
    tv = 0
    base = 0
    for w, v in zip(flat[0::2], flat[1::2]):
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

    # Rough cost model, in nanoseconds, calibrated on local benchmarks:
    # list DP ~80 ns per item-cell (three row passes); packed DP ~14
    # bigint ops per item, ~0.21 ns per packed bit plus ~900 ns overhead;
    # MITM ~350 ns per generated subset element before pruning.
    best = None
    kind = ""
    cost_cap = n * eff
    cost_val = n * tv
    est = 80 * (cost_cap if cost_cap < cost_val else cost_val)
    best, kind = est, ("cap" if cost_cap <= cost_val else "val")
    bits_cap = (eff + 1) * (tv.bit_length() + 2)
    if bits_cap <= _PACK_MAX_BITS:
        est = n * (bits_cap * 0.21 + 900)
        if est < best:
            best, kind = est, "cap_packed"
    bits_val = (tv + 1) * (tw.bit_length() + 3)
    if bits_val <= _PACK_MAX_BITS:
        est = n * (bits_val * 0.21 + 900)
        if est < best:
            best, kind = est, "val_packed"
    if n <= 30:
        est = (1 << (n // 2 + 1)) * 350
        if est < best:
            best, kind = est, "mitm"

    if kind == "cap":
        return base + _dp_cap(ws, vs, eff)
    if kind == "val":
        return base + _dp_val(ws, vs, cap, tv)
    if kind == "cap_packed":
        return base + _dp_cap_packed(ws, vs, eff, tv)
    if kind == "val_packed":
        return base + _dp_val_packed(ws, vs, cap, tv, tw)
    return base + _mitm(ws, vs, cap)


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
