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
(shift, add, and a SWAR per-cell max/min).  Meet in the middle carries
subsets as packed ints and, while that pays, Pareto-prunes the
partial subset lists as it goes; both halves end as Pareto
frontiers and combine in a single sweep.  Before it runs, an exact
branch and bound over the efficiency order gets a node budget --
the strongly correlated cases that resist every reduction are
usually decided there in a few thousand nodes -- and meet in the
middle only runs if the budget runs out.

Before any of that, two exact reductions try to shrink the case.
Items sharing one weight are dominated by the heaviest-hitting of
their class: at most cap // w of them can ever be taken, so only the
top cap // w values of each weight class can appear in an optimum.
And a Lagrangian (reduced-cost) fixing pass around the LP break item
proves most items in or out: with lambda = v_b / w_b for the break
item b, every feasible set S satisfies

    w_b * value(S) <= w_b * min(cap, total weight)
                      + sum_{i in S} (w_b * v_i - v_b * w_i),

so an item whose reduced cost is large and positive belongs to every
optimal solution, and one whose reduced cost is large and negative
belongs to none, once the gap to a greedy lower bound is beaten.
Only the unfixed core is solved, by the same engines; if the core is
not clearly cheaper than the whole case, the case runs unreduced.
Both reductions are exact: the optimum never changes.
"""

import os
from bisect import bisect_right
from heapq import nlargest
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


_PACK_CACHE = {}


def _pack_setup(cells, B):
    """(repunit, guard pattern, full mask) for a packed row shape;
    cached, since batches of small cases share shapes and the setup
    (a bigint division for the repunit) costs as much as an item
    update or two."""
    key = (cells, B)
    hit = _PACK_CACHE.get(key)
    if hit is None:
        P = _repunit(cells, B)
        hit = (P, P << (B - 1), (1 << (B * cells)) - 1)
        _PACK_CACHE[key] = hit
    return hit


def _dp_cap_packed(ws, vs, eff, tv):
    """Max value with total weight at most eff (packed engine)."""
    cells = eff + 1
    B = tv.bit_length() + 2        # cell sums stay < 2^(B-1): max is 2*tv
    P, G, mask = _pack_setup(cells, B)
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
    P, G, mask = _pack_setup(cells, B)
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

def _frontier_packed(ws, vs, cap, sh):
    """Pareto frontier of the subset sums of (ws, vs) with weight at
    most cap, as parallel (weights, values) lists, weights ascending
    and values strictly increasing.  Subsets are carried as single
    packed ints (weight << sh | value; every subset value sum is at
    most the case total, so the fields never overlap and the int
    order is the lexicographic (weight, value) order).  Generation
    doubles the raw list; while that pays, the list is Pareto-pruned
    in place (sort + dominance scan) -- a dominated subset can be
    dropped because every completion of it is dominated by the same
    completion of its dominator.  If a prune barely shrinks the list
    (densely correlated items), pruning stops and generation runs raw
    to the final sort + scan."""
    mask = (1 << sh) - 1
    sw = [0]
    prune = True
    for w, v in zip(ws, vs):
        d = (w << sh) | v
        sw += [x + d for x in sw]
        if prune and len(sw) >= 8192:
            sw.sort()
            kept = []
            best = -1
            for x in sw:
                if (x >> sh) > cap:
                    break
                vv = x & mask
                if vv > best:
                    kept.append(x)
                    best = vv
            if len(kept) * 4 <= len(sw) * 3:
                sw = kept
            else:
                prune = False
    sw.sort()
    pw = []
    pv = []
    best = -1
    for x in sw:
        w = x >> sh
        if w > cap:
            break
        v = x & mask
        if v > best:
            pw.append(w)
            pv.append(v)
            best = v
    return pw, pv


def _mitm(ws, vs, cap):
    """Meet in the middle; exact for n <= 30 or so.  Both halves are
    pruned to their Pareto frontiers, then combined in one sweep:
    as the first half's weight grows, the room left shrinks, so the
    best partner in the second half only moves backwards."""
    n = len(ws)
    half = n // 2
    tv = 0
    for v in vs:
        tv += v
    sh = tv.bit_length() or 1
    aw, av = _frontier_packed(ws[:half], vs[:half], cap, sh)
    bw, bv = _frontier_packed(ws[half:], vs[half:], cap, sh)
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


# ------------------------------------------------------------------- BnB

def _bnb(ws, vs, cap, budget):
    """Exact branch and bound over the efficiency order; returns the
    optimum, or None if the node budget runs out first (the caller
    then falls back to meet in the middle).

    Items are sorted by decreasing efficiency.  The sort starts from
    float keys and is then made exact by insertion passes with
    cross-multiplied comparisons, so the order is the true LP order.
    With prefix sums in that order, the fractional fill of the
    undecided tail is the subproblem's LP optimum, and its floor is
    a rigorous upper bound on the integer optimum (the optimum is an
    integer no larger than the LP value), so a node whose floored
    bound does not beat the incumbent is pruned exactly.  The search
    is depth-first, include branch first, seeded with the greedy
    fill; strongly correlated cases -- the ones the Lagrangian
    fixing cannot shrink, because their LP gap dwarfs every reduced
    cost -- are decided here in a few thousand nodes."""
    n = len(ws)
    order = sorted(range(n), key=lambda i: vs[i] / ws[i], reverse=True)
    # exact-order fix-up: insertion passes with exact comparisons
    for i in range(1, n):
        j = i
        oj = order[j]
        vj = vs[oj]
        wj = ws[oj]
        while j > 0:
            op = order[j - 1]
            if vj * ws[op] > vs[op] * wj:
                order[j] = op
                j -= 1
            else:
                break
        order[j] = oj
    W = [ws[i] for i in order]
    V = [vs[i] for i in order]
    pw = [0] * (n + 1)
    pv = [0] * (n + 1)
    for i in range(n):
        pw[i + 1] = pw[i] + W[i]
        pv[i + 1] = pv[i] + V[i]
    best = 0
    rem = cap
    for i in range(n):
        if W[i] <= rem:
            rem -= W[i]
            best += V[i]
    nodes = 0
    stack = [(0, cap, 0)]
    pop = stack.pop
    push = stack.append
    br = bisect_right
    while stack:
        i, rem, val = pop()
        if val > best:
            best = val
        if i >= n:
            continue
        nodes += 1
        if nodes > budget:
            return None
        base = pw[i]
        j = br(pw, base + rem, i, n + 1) - 1
        bound = val + (pv[j] - pv[i])
        if j < n:
            left = rem - (pw[j] - base)
            if left:
                bound += (left * V[j]) // W[j]
        if bound <= best:
            continue
        push((i + 1, rem, val))
        w = W[i]
        if w <= rem:
            push((i + 1, rem - w, val + V[i]))
    return best


# --------------------------------------------------------------- dispatch

_PACK_MAX_BITS = 1 << 25           # packed rows are at most ~4 MB ints


def _estimate(n, eff, tv, tw):
    """Rough cost of the cheapest engine for an n-item case, in
    nanoseconds, calibrated on local benchmarks: list DP ~80 ns per
    item-cell (three row passes); packed DP ~14 bigint ops per item,
    ~0.21 ns per packed bit plus ~900 ns overhead; MITM ~350 ns per
    generated subset element before pruning.  Returns (cost, kind)."""
    cost_cap = n * eff
    cost_val = n * tv
    best = 80 * (cost_cap if cost_cap < cost_val else cost_val)
    kind = "cap" if cost_cap <= cost_val else "val"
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
    return best, kind


def _dispatch(ws, vs, cap, tw, tv):
    """Optimum of an already filtered case via the cheapest engine."""
    n = len(ws)
    if n == 0:
        return 0
    eff = cap if cap < tw else tw
    _, kind = _estimate(n, eff, tv, tw)
    if kind == "cap":
        return _dp_cap(ws, vs, eff)
    if kind == "val":
        return _dp_val(ws, vs, cap, tv)
    if kind == "cap_packed":
        return _dp_cap_packed(ws, vs, eff, tv)
    if kind == "val_packed":
        return _dp_val_packed(ws, vs, cap, tv, tw)
    # BnB race, bounded (v6.1 diagnosis 2026-12-09): the race is only
    # worth its worst case when meet-in-the-middle itself is expensive,
    # and only when the efficiencies spread enough for the LP bound to
    # prune.  A flat 60,000-node budget wastes ~43 ms on the low-spread
    # cases where the bound cannot prune at all (measured: ~31% of
    # strong-correlation cases exhaust it, and the race then costs up to
    # 35x the MITM it was meant to replace).  So the budget is the MITM
    # estimate itself in node units (~720 ns/node), and the race is
    # skipped outright when the relative efficiency spread is under
    # 1e-3 (exhaustion is near-certain there: 100% at spread <=1e-4,
    # 93% at ~1e-4..1e-3, 20% at ~1e-3..1e-2, 0% above 1e-2).
    mitm_est = (1 << (n // 2 + 1)) * 350
    budget = mitm_est // 720
    if budget > 60000:
        budget = 60000
    if budget > 0:
        effs = [v / w for w, v in zip(ws, vs)]
        mx = max(effs)
        mn = min(effs)
        if mx <= 0 or (mx - mn) / mx >= 1e-3:
            ans = _bnb(ws, vs, cap, budget)
            if ans is not None:
                return ans
    return _mitm(ws, vs, cap)


# -------------------------------------------------------------- reductions

def _class_reduce(ws, vs, cap):
    """Keep, per distinct weight w, only the cap // w largest values.

    Exact: a feasible set holds at most cap // w items of weight w,
    and swapping a kept-out item for an unused kept one of the same
    weight never lowers the value, so some optimum survives.  Returns
    the reduced (ws, vs), or None when the reduction is not clearly
    worthwhile (few duplicates, or barely anything dropped)."""
    if cap <= 8192:
        # Counting slots beat a dict of lists when weights are small:
        # one index + append per item, no hashing.
        slots = [None] * (cap + 1)
        distinct = 0
        for w, v in zip(ws, vs):
            g = slots[w]
            if g is None:
                slots[w] = [v]
                distinct += 1
            else:
                g.append(v)
        if distinct * 4 > len(ws):
            return None            # weights barely repeat: no gain
        grouped = ((w, g) for w, g in enumerate(slots) if g is not None)
    else:
        groups = {}
        for w, v in zip(ws, vs):
            g = groups.get(w)
            if g is None:
                groups[w] = [v]
            else:
                g.append(v)
        if len(groups) * 4 > len(ws):
            return None            # weights barely repeat: no gain
        grouped = groups.items()
    nws = []
    nvs = []
    for w, g in grouped:
        k = cap // w
        if len(g) > k:
            if k == 1:
                g = [max(g)]
            elif k * 4 < len(g):
                g = nlargest(k, g)
            else:
                g.sort(reverse=True)
                del g[k:]
        nws += [w] * len(g)
        nvs += g
    if len(nws) * 10 > len(ws) * 7:
        return None                # dropped too little to pay off
    return nws, nvs


def _core_solve(ws, vs, cap, tw, tv):
    """Lagrangian core reduction; returns the exact optimum of the
    filtered case, or None to decline and let the caller dispatch the
    whole case.

    Items are sorted by decreasing efficiency (float keys -- the
    fixing below is valid for any lambda and any feasible lower bound,
    so the order only affects how much gets fixed, never correctness).
    The break item b is the first that does not fit into the greedy
    prefix; lambda = v_b / w_b.  With RC_i = w_b * v_i - v_b * w_i and
    P the sum of the positive RC_i, every feasible S obeys

        w_b * value(S) <= w_b * eff + sum_{i in S} RC_i
                       <= w_b * eff + P          (eff = min(cap, tw))

    so, writing LB for a greedy lower bound, an item with
    RC_i >= w_b * eff + P - w_b * LB + 1 is in every optimal solution
    (any solution without it scores at most LB - 1), and an item with
    RC_i <= w_b * LB - 1 - w_b * eff - P is in none.  The thresholds
    always satisfy hi >= 1 and lo <= -1 (the bound above with S an
    optimal solution gives w_b * eff + P >= w_b * LB), so items with
    RC_i = 0 are never fixed.  The unfixed core is solved exactly by
    the usual dispatch; if its estimated cost plus the reduction's
    own cost is not clearly below the whole case's, decline."""
    n = len(ws)
    if n < 16:
        return None
    eff = cap if cap < tw else tw
    full_cost, _ = _estimate(n, eff, tv, tw)
    if full_cost < 60000:
        return None
    effs = [v / w for w, v in zip(ws, vs)]
    order = sorted(range(n), key=effs.__getitem__, reverse=True)

    # Break item and prefix lower bound.
    pw = 0
    lb = 0
    b = -1
    for idx in order:
        w = ws[idx]
        if pw + w > cap:
            b = idx
            break
        pw += w
        lb += vs[idx]
    if b < 0:
        return None                # everything fits; caller handles it

    # Greedy fill lower bound (skip what does not fit, keep going).
    rem = cap
    g = 0
    for idx in order:
        w = ws[idx]
        if w <= rem:
            rem -= w
            g += vs[idx]
    if g > lb:
        lb = g
    # Greedy fill with the break item forced in first.
    wb = ws[b]
    rem = cap - wb
    g = vs[b]
    for idx in order:
        if idx == b:
            continue
        w = ws[idx]
        if w <= rem:
            rem -= w
            g += vs[idx]
    if g > lb:
        lb = g

    p = vs[b]
    q = wb
    rcs = [0] * n
    P = 0
    for i in range(n):
        rc = q * vs[i] - p * ws[i]
        rcs[i] = rc
        if rc > 0:
            P += rc
    peff = p * eff
    qlb = q * lb
    hi = peff + P - qlb + 1        # fix in  iff RC_i >= hi
    lo = qlb - 1 - peff - P        # fix out iff RC_i <= lo
    cw = []
    cv = []
    fixed_v = 0
    fixed_w = 0
    for i in range(n):
        rc = rcs[i]
        if rc >= hi:
            fixed_v += vs[i]
            fixed_w += ws[i]
        elif rc > lo:
            cw.append(ws[i])
            cv.append(vs[i])
    cap2 = cap - fixed_w
    if cap2 < 0:
        return None                # cannot happen; defensive
    cn = len(cw)
    if cn == 0:
        return fixed_v
    ctw = 0
    ctv = 0
    for w, v in zip(cw, cv):
        ctw += w
        ctv += v
    if ctw <= cap2:
        return fixed_v + ctv
    core_cost, _ = _estimate(cn, cap2 if cap2 < ctw else ctw, ctv, ctw)
    # Reduction overhead: the sort plus a few linear passes, some with
    # bigint multiplies; ~30 ns per sort comparison level, ~700 ns
    # per item of passes.
    overhead = n * (n.bit_length() * 30 + 700)
    if overhead + core_cost >= 0.85 * full_cost:
        return None
    return fixed_v + _dispatch(cw, cv, cap2, ctw, ctv)


def _solve(cap, flat):
    """flat is [w0, v0, w1, v1, ...] for one case; returns the optimum."""
    if len(flat) >= 10000 and cap >= 1 << 50:
        # Huge-capacity batch: if everything fits, the filter below
        # would only confirm it; the slice sums settle it directly.
        # (Any nonpositive value sends us to the general path.)
        if sum(flat[0::2]) <= cap and min(flat[1::2]) > 0:
            return sum(flat[1::2])
    ws = []
    vs = []
    tw = 0
    tv = 0
    base = 0
    wa = ws.append
    va = vs.append
    for w, v in zip(flat[0::2], flat[1::2]):
        if v <= 0 or w > cap:
            continue
        if w == 0:
            base += v
            continue
        wa(w)
        va(v)
        tw += w
        tv += v
    n = len(ws)
    if n == 0:
        return base
    if tw <= cap:
        return base + tv

    if n >= 1000 and cap <= 100000:
        reduced = _class_reduce(ws, vs, cap)
        if reduced is not None:
            ws, vs = reduced
            tw = 0
            tv = 0
            for w, v in zip(ws, vs):
                tw += w
                tv += v
            if tw <= cap:
                return base + tv

    if n <= 16:
        # Tiny grid: the packed capacity DP is always the cheapest
        # engine here (the cost model agrees throughout this box);
        # skip the reduction and dispatch layers entirely.
        eff = cap if cap < tw else tw
        if eff <= 256 and eff <= tv and tv <= 16384:
            return base + _dp_cap_packed(ws, vs, eff, tv)

    core = _core_solve(ws, vs, cap, tw, tv)
    if core is not None:
        return base + core
    return base + _dispatch(ws, vs, cap, tw, tv)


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
