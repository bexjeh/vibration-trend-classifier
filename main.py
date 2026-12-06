#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one JSON line {"timestamps": [...], "values": [...]} from each .in file
in MAKEFUN_INPUT_DIR (default /input) and writes one JSON line
{"label": ..., "onset_time": ...} to the matching .out file in
MAKEFUN_OUTPUT_DIR (default /output).  Python 3.13 standard library only.
Deterministic; O(n log n) time.

Method (all levels in log10 amplitude, where multiplicative changes are
additive and heavy-tailed noise stays tame):

1. Drop the inactive floor.  The sensor logs a very low floor level while
   the machine is off; those readings are not the baseline.  The floor is
   the lowest cluster of log-values, split off at the biggest gap in the
   lower part of the sorted values, when the low cluster looks like a floor
   (its raw median is tiny, or it is a small fraction of the next level, or
   it interleaves in time with much higher readings across a wide gap).
2. Rules A/B on the remaining active readings (glitches kept as timestamps):
   fewer than 15 active readings, or an active span under 14 days, means
   insufficient_data regardless of shape.
3. Remove isolated glitches: a reading far from the median of its four
   nearest neighbours while those neighbours agree with each other.
4. Change-point scan with prefix sums: the split maximising
   (post mean - pre mean) in log space, requiring at least 6 pre readings
   spanning 10 days and 7 post readings spanning 14 days.  A candidate is
   confirmed only when the median of the first post readings sits clearly
   above the early baseline.
5. Onset is found by walking back from the split while the local median
   stays above the baseline, and is reported as the midpoint of the two
   readings bracketing the departure.
6. Shape: a post-onset peak (3-reading medians) that then falls most of
   the way back to the baseline is a spike_recovery; a level that keeps
   climbing through the end is a sustained_rise; a later post region that
   is bimodal (readings at the old level persist) is a reshuffle of the
   old operating levels, not a change; otherwise the new level is a
   step_stable.
7. Rule C: with A/B satisfied, an upward departure confined to the last
   2-5 readings, within 7 days of the last active reading, and not a
   decaying restart transient or a return to an earlier high level, means
   insufficient_data.  Anything else with no confirmed change is no_change.
"""

import json
import math
import os
from statistics import median

LABELS = (
    "sustained_rise",
    "step_stable",
    "spike_recovery",
    "no_change",
    "insufficient_data",
)

# Thresholds, in log10 amplitude units unless noted.
GAP_MIN = 0.15        # smallest value gap that can separate the floor cluster
FLOOR_MED_MAX = 0.15  # a cluster whose raw median is at most this is floor-like
RATIO_MAX = 0.12      # low/high median ratio at most this is floor-like
BIG_GAP = 0.28        # wide gap that, with time interleave, marks a floor
DEP_MIN = 0.07        # smallest confirmed departure from the early baseline
SCAN_MIN = 0.05       # smallest scan mean-difference for a candidate change
WALK_DELTA = 0.06     # walk-back departure threshold
WALK_DELTA_RISE = 0.035  # finer walk-back once a rise is known
SPIKE_PEAK_MIN = 0.12    # peak must clear the baseline by this much
SPIKE_DROP_MIN = 0.10    # peak must fall back by at least this much
RISE_MIN = 0.10          # late-vs-middle gain that marks a continuing rise
RISE_SLOPE_MIN = 0.0025  # post-onset log slope (dex/day) that marks a rise


def remove_floor(pts):
    """Drop low inactive-floor readings. pts is a list of (time, log value)
    in time order; returns the filtered list, still in time order."""
    for _ in range(2):
        n = len(pts)
        if n < 8:
            break
        ordered = sorted(pts, key=lambda p: p[1])
        best_gap = 0.0
        best_i = -1
        # Largest gap in the lower part of the sorted values.  The cap is
        # high (0.95) because a mostly-inactive series can be 90% floor;
        # the floor-like test below, not the cap, guards a late step.
        for i in range(1, n):
            if i >= 0.95 * n or n - i < 4:
                break
            gap = ordered[i][1] - ordered[i - 1][1]
            if gap >= GAP_MIN and gap > best_gap:
                best_gap = gap
                best_i = i
        if best_i < 0:
            break
        low = ordered[:best_i]
        high = ordered[best_i:]
        low_med = median([10.0 ** p[1] for p in low])
        high_med = median([10.0 ** p[1] for p in high])
        ratio = low_med / high_med if high_med > 0 else 1.0
        t_high_min = min(p[0] for p in high)
        n_low_after = sum(1 for p in low if p[0] > t_high_min)
        interleaves = n_low_after >= 2
        floor_like = (
            low_med <= FLOOR_MED_MAX
            or ratio <= RATIO_MAX
            or (interleaves and best_gap >= BIG_GAP)
        )
        if not floor_like:
            break
        cut = ordered[best_i][1]
        pts = [p for p in pts if p[1] >= cut]
    return pts


def remove_glitches(pts):
    """Drop isolated spikes/dips: a reading far from the median of its four
    nearest neighbours while those neighbours agree with each other."""
    n = len(pts)
    ys = [p[1] for p in pts]
    kept = []
    for i in range(n):
        lo = max(0, i - 2)
        hi = min(n, i + 3)
        neigh = ys[lo:i] + ys[i + 1:hi]
        if len(neigh) >= 2:
            mid = median(neigh)
            if abs(ys[i] - mid) > 0.5 and (max(neigh) - min(neigh)) < 0.45:
                continue
        kept.append(pts[i])
    return kept


def _median_of(vals):
    return median(vals)


def _mode_level(vals):
    """Baseline as the median of the densest 0.10-dex window of the
    pre-change readings: the level the series spends most time at.  Unlike
    a trimmed median, a slow rise's continuum cannot drag it upward, and
    unlike the first readings it is not fooled by an early dip level."""
    srt = sorted(vals)
    best = None
    lo = 0
    for hi in range(len(srt)):
        while srt[hi] - srt[lo] > 0.10:
            lo += 1
        cnt = hi - lo + 1
        if best is None or cnt > best[0]:
            best = (cnt, lo, hi)
    cnt, lo, hi = best
    if cnt < 4:
        return None
    return median(srt[lo:hi + 1])


def _baseline_level(vals):
    """Median of the pre-change readings, trimmed of the elevated tail so
    that a late split (mid-rise) does not inflate the baseline."""
    cur = list(vals)
    for _ in range(12):
        med = median(cur)
        cut = med + 0.10
        trimmed = [v for v in cur if v <= cut]
        if len(trimmed) < 6 or len(trimmed) == len(cur):
            break
        cur = trimmed
    return median(cur)


def _solve3(a, b):
    """Solve a 3x3 linear system by Gaussian elimination; None if singular."""
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(3):
        piv = max(range(col, 3), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-12:
            return None
        m[col], m[piv] = m[piv], m[col]
        for r in range(col + 1, 3):
            f = m[r][col] / m[col][col]
            for c in range(col, 4):
                m[r][c] -= f * m[col][c]
    x = [0.0, 0.0, 0.0]
    for r in (2, 1, 0):
        s = m[r][3] - sum(m[r][c] * x[c] for c in range(r + 1, 3))
        x[r] = s / m[r][r]
    return x


def refine_rise_onset(t, y, j0, base):
    """For a continuing rise, refine the onset from the rise shape: fit a
    quadratic in time to the clearly-rising readings.  An accelerating rise
    is a quadratic whose vertex is the onset (no baseline needed); a
    near-linear rise is extrapolated back to the baseline; a saturating
    (concave) rise is not refined, since the walk-back is already accurate
    there and extrapolation lands too early.  Returns a time, or None when
    the fit is poor or the answer is not credible."""
    n = len(t)
    t0 = t[j0]
    span = t[n - 1] - t0
    if span < 10.0:
        return None
    idx = [i for i in range(j0, n) if y[i] > base + 0.05]
    if len(idx) < 8:
        return None
    us = [(t[i] - t0) / span for i in idx]
    vs = [y[i] for i in idx]

    def fit(us_, vs_):
        mat = [[0.0] * 3 for _ in range(3)]
        rhs = [0.0] * 3
        for u, v in zip(us_, vs_):
            p = [1.0, u, u * u]
            for i in range(3):
                rhs[i] += p[i] * v
                for k in range(3):
                    mat[i][k] += p[i] * p[k]
        return _solve3(mat, rhs)

    coef = fit(us, vs)
    if coef is None:
        return None
    # One round of outlier rejection, then refit.
    a, b, c = coef
    res = [abs(a + b * u + c * u * u - v) for u, v in zip(us, vs)]
    med_res = median(res)
    keep = [k for k in range(len(us)) if res[k] <= max(0.08, 3.0 * med_res)]
    if 8 <= len(keep) < len(us):
        coef = fit([us[k] for k in keep], [vs[k] for k in keep])
        if coef is None:
            return None
        a, b, c = coef
        res = [
            abs(a + b * us[k] + c * us[k] * us[k] - vs[k]) for k in keep
        ]
    res_sorted = sorted(res)
    med_abs = res_sorted[len(res_sorted) // 2]
    p90 = res_sorted[(9 * len(res_sorted)) // 10]
    if med_abs > 0.04 or p90 > 0.10:
        return None
    # A saturating (log-like) rise fits a concave quadratic; extrapolating
    # it back to the baseline lands too early, while the walk-back onset
    # is already accurate for such a rise, so do not refine it.
    if c < -0.15:
        return None
    # An accelerating rise is a convex quadratic whose vertex is the
    # onset (the fit's minimum sits on the baseline).  Use the vertex when
    # it is credible; a kinked (piecewise-linear) rise fails the
    # vertex-value check and falls through to the root method.
    if c > 1e-9:
        u_vert = -b / (2.0 * c)
        t_vert = t0 + u_vert * span
        f_vert = a + b * u_vert + c * u_vert * u_vert
        if (
            t0 - 15.0 <= t_vert <= t0 + 1.0
            and abs(f_vert - base) <= 0.05
        ):
            return t_vert
    # Near-linear rise: extrapolate the fit back to the baseline.
    d0 = a - base
    roots = []
    if abs(c) < 1e-12:
        if abs(b) > 1e-12:
            roots.append(-d0 / b)
    else:
        disc = b * b - 4 * c * d0
        if disc >= 0:
            sq = math.sqrt(disc)
            roots.append((-b - sq) / (2 * c))
            roots.append((-b + sq) / (2 * c))
    for u in roots:
        t_root = t0 + u * span
        if t[0] <= t_root <= t0 + 1.0 and t_root >= t0 - 30.0:
            return t_root
    return None


def _post_slope(t, y, j0):
    """Least-squares slope (log units per day) of the readings from j0 on."""
    n = len(t)
    if n - j0 < 8:
        return 0.0
    mt = sum(t[j0:]) / (n - j0)
    my = sum(y[j0:]) / (n - j0)
    num = 0.0
    den = 0.0
    for i in range(j0, n):
        dt = t[i] - mt
        num += dt * (y[i] - my)
        den += dt * dt
    return num / den if den > 0 else 0.0


def _walk_back(t, y, start, base, delta):
    """Walk left from index start while the readings stay above base + delta.
    A reading only counts as part of the departure when it is itself above
    the threshold and its neighbours confirm it; a single dip reading
    inside the departure may be skipped."""
    j = start
    while j > 0:
        if y[j - 1] > base + delta and median(y[j - 1:j + 2]) > base + delta:
            j -= 1
        elif (
            j > 1
            and y[j - 2] > base + delta
            and median(y[j - 2:j + 1]) > base + delta
        ):
            j -= 2
        else:
            break
    return j


def find_change(pts):
    """Return (label, onset) for a confirmed change, else None."""
    n = len(pts)
    if n < 13:
        return None
    t = [p[0] for p in pts]
    y = [p[1] for p in pts]
    # Prefix sums for O(1) segment means.
    pref = [0.0] * (n + 1)
    for i in range(n):
        pref[i + 1] = pref[i] + y[i]
    best_k = -1
    best_diff = 0.0
    for k in range(6, n - 6):
        if t[k - 1] - t[0] < 10.0 or t[n - 1] - t[k] < 14.0:
            continue
        diff = (pref[n] - pref[k]) / (n - k) - pref[k] / k
        if diff > best_diff:
            best_diff = diff
            best_k = k
    if best_k < 0 or best_diff < SCAN_MIN:
        return None
    # Early baseline: the level the pre-split readings spend most time
    # at (densest window), falling back to the trimmed median when the
    # mode window is too thin.  A late split (mid-rise) must not inflate
    # the baseline, which a plain median of the pre-split readings does.
    base = _mode_level(y[:best_k])
    if base is None:
        base = _baseline_level(y[:best_k])
    post_med = _median_of(y[best_k:best_k + 7])
    dep = post_med - base
    if dep < DEP_MIN:
        return None
    j = _walk_back(t, y, best_k, base, WALK_DELTA)
    onset = (t[j - 1] + t[j]) / 2.0 if j > 0 else t[0]
    # Post-onset shape, binned by time quarters of the post span.  The
    # peak uses 3-reading medians so a short multi-day elevation is not
    # diluted by surrounding baseline readings.
    span = t[n - 1] - t[j]
    peak = None
    for s in range(j, n - 2):
        w = _median_of(y[s:s + 3])
        if peak is None or w > peak:
            peak = w
    if peak is None:
        peak = max(y[j:])
    late_vals = [y[i] for i in range(j, n) if t[i] >= t[j] + 0.75 * span]
    if len(late_vals) < 3:
        late_vals = y[-7:]
    late_med = _median_of(late_vals)
    mid_vals = [
        y[i] for i in range(j, n)
        if t[j] + 0.25 * span <= t[i] < t[j] + 0.75 * span
    ]
    if len(mid_vals) < 3:
        mid_vals = y[j + (n - j) // 4:j + (3 * (n - j)) // 4] or y[j:]
    mid_med = _median_of(mid_vals)
    # A reshuffle of recurring operating levels is not a level change: if
    # the later post readings contain BOTH the old level (near the early
    # baseline) and the new level (near the peak), the old level persists
    # alongside the new one and the departure is a mix change, not a new
    # level.  A spike's late region holds only the recovery (near the
    # baseline) and a step's only the new level, so neither counts.
    if dep < 0.25 and peak - base > 0.10:
        late_post = [
            y[i] for i in range(j, n) if t[i] >= t[j] + 0.4 * span
        ]
        near_old = sum(1 for v in late_post if abs(v - base) <= 0.03)
        near_new = sum(1 for v in late_post if abs(v - peak) <= 0.03)
        if near_old >= 2 and near_new >= 2:
            return None
    # Spike: a genuine multi-reading, multi-day elevation that recovers.
    elev = [(t[i], y[i]) for i in range(j, n) if y[i] > base + 0.07]
    elev_span = 0.0
    if elev:
        elev_span = max(e[0] for e in elev) - min(e[0] for e in elev)
    if (
        peak - base > SPIKE_PEAK_MIN
        and peak - late_med > SPIKE_DROP_MIN
        and peak - mid_med > SPIKE_DROP_MIN
        and (peak - late_med) / (peak - base) > 0.5
        and len(elev) >= 5
        and elev_span >= 2.0
    ):
        # The spike's onset is where its elevation starts, not the
        # walk-back point: the global scan can lock onto an earlier
        # level-block boundary while the peak sits days later.  Walk back
        # from the peak window while the 3-reading median stays elevated
        # above the LOCAL pre-peak level (the level just before the spike),
        # not the global baseline: with recurring operating levels the
        # global baseline can sit below the pre-spike level, and the walk
        # would otherwise run back through the whole high block.
        pk = max(range(j, n - 2), key=lambda s: _median_of(y[s:s + 3]))
        # The local level is the few readings immediately before the peak:
        # a wider window can straddle an operating-level block boundary
        # and its median then falls between the levels.  But when the peak
        # sits late in a long plateau, those readings are the spike itself
        # (far above the baseline), so fall back to the global baseline.
        pre_pk = y[max(j, pk - 5):pk]
        local = _median_of(pre_pk) if len(pre_pk) >= 3 else base
        if local - base > 0.35:
            local = base
        thr = max(base, local) + 0.06
        s0 = pk
        while s0 > j and _median_of(y[max(j, s0 - 2):s0 + 1]) > thr:
            s0 -= 1
        onset = (t[s0 - 1] + t[s0]) / 2.0 if s0 > 0 else t[0]
        return ("spike_recovery", onset)
    # Rise: the level keeps climbing through the end.  A flattening
    # (log-like) rise shows only a small late-minus-mid gap, so also
    # accept a sustained positive post-onset slope.
    slope = _post_slope(t, y, j)
    if late_med - mid_med > RISE_MIN or (
        slope > RISE_SLOPE_MIN and late_med - mid_med > 0.02
    ):
        j2 = _walk_back(t, y, best_k, base, WALK_DELTA_RISE)
        onset = (t[j2 - 1] + t[j2]) / 2.0 if j2 > 0 else t[0]
        refined = refine_rise_onset(t, y, j2, base)
        if refined is not None:
            onset = refined
        return ("sustained_rise", onset)
    return ("step_stable", onset)


def find_spike(pts):
    """Dedicated spike detector for elevations too small to move the
    whole-series mean: a rolling-median peak well above the pre level, with
    the level returning to baseline afterwards.  Returns
    (label, onset) or None."""
    n = len(pts)
    if n < 20:
        return None
    t = [p[0] for p in pts]
    y = [p[1] for p in pts]
    best_s, best_w = -1, None
    for s in range(n - 2):
        w = _median_of(y[s:s + 3])
        if best_w is None or w > best_w:
            best_w, best_s = w, s
    if best_s < 6 or t[best_s - 1] - t[0] < 10.0:
        return None
    pre = y[max(0, best_s - 15):best_s]
    pre_sorted = sorted(pre)
    base_hi = _median_of(pre_sorted[len(pre_sorted) // 2:])
    base_all = _median_of(pre)
    if best_w - base_hi < 0.15:
        return None
    post = y[best_s + 3:best_s + 18]
    if len(post) < 5 or t[best_s + 3 + len(post) - 1] - t[best_s + 3] < 5.0:
        return None
    post_med = _median_of(post)
    if abs(post_med - base_all) > 0.15:
        return None
    if (best_w - post_med) / (best_w - base_all) < 0.5:
        return None
    # Elevated run around the peak window, allowing single-dip readings.
    thr = base_hi + 0.06
    lo = best_s
    while lo > 0 and _median_of(y[max(0, lo - 2):lo + 1]) > thr:
        lo -= 1
    hi = best_s + 2
    while hi + 1 < n and _median_of(y[hi:hi + 3]) > thr:
        hi += 1
    run = [i for i in range(lo, hi + 1) if y[i] > thr]
    if len(run) < 3 or hi - lo + 1 < 3 or t[hi] - t[lo] < 2.0:
        return None
    first = run[0]
    if n - first < 7 or t[n - 1] - t[first] < 14.0:
        return None
    onset = (t[first - 1] + t[first]) / 2.0 if first > 0 else t[0]
    return ("spike_recovery", onset)


def check_rule_c(clean, active):
    """Rule C: a clear upward departure only at the very end, with 2-5
    elevated readings, recent enough to be unjudgeable."""
    n = len(clean)
    if n < 8:
        return False
    m0 = max(6, (4 * n) // 5)
    pre_level = _median_of([p[1] for p in clean[:m0]])
    j = n
    # Scan back over clearly elevated readings only: a marginal noise
    # reading just above a low threshold would otherwise stretch the tail
    # across a gap and break the time condition.  Also stop at a time gap:
    # the tail is a run of consecutive readings, not readings separated by
    # days of silence.
    while j > 0 and clean[j - 1][1] > pre_level + 0.10:
        if j < n and clean[j][0] - clean[j - 1][0] > 3.0:
            break
        j -= 1
    m = n - j
    if m < 2 or m > 5:
        return False
    tail = [p[1] for p in clean[j:]]
    tail_med = _median_of(tail)
    pre = [p[1] for p in clean[max(0, j - 10):j]]
    if len(pre) < 3:
        return False
    pre_med = _median_of(pre)
    if tail_med - pre_med <= 0.12:
        return False
    if min(tail) - pre_med <= 0.06:
        return False
    # A decaying restart transient is not a departure: compare the first
    # tail reading with the last (with only 2 tail readings the old
    # first-two/last-two comparison was vacuous).
    if tail[0] - tail[-1] > 0.08:
        return False
    # A return to an earlier high regime is not a new departure.
    for s in range(0, max(0, j - 11)):
        w = _median_of([p[1] for p in clean[s:s + 7]])
        if abs(w - tail_med) <= 0.04:
            return False
    # Time condition on the full active timestamps (glitches kept).
    t_tail_first = clean[j][0]
    earlier = [p[0] for p in active if p[0] < t_tail_first]
    if not earlier:
        return False
    t_pre_last = max(earlier)
    t_last = active[-1][0]
    if t_last - (t_pre_last + t_tail_first) / 2.0 >= 7.0:
        return False
    return True


def classify(timestamps, values):
    """Return (label, onset_time or None) for one series."""
    pts = [
        (timestamps[i], math.log10(values[i])) for i in range(len(timestamps))
    ]
    pts.sort(key=lambda p: p[0])
    active = remove_floor(pts)
    # Rules A and B take precedence regardless of shape.
    if len(active) < 15:
        return ("insufficient_data", None)
    if active[-1][0] - active[0][0] < 14.0:
        return ("insufficient_data", None)
    clean = remove_glitches(active)
    found = find_change(clean)
    if found is not None:
        label, onset = found
        return (label, round(float(onset), 4))
    found = find_spike(clean)
    if found is not None:
        label, onset = found
        return (label, round(float(onset), 4))
    if check_rule_c(clean, active):
        return ("insufficient_data", None)
    return ("no_change", None)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return 0
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        in_path = os.path.join(in_dir, name)
        out_path = os.path.join(out_dir, stem + ".out")
        try:
            with open(in_path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            label, onset = classify(data["timestamps"], data["values"])
        except Exception:
            label, onset = "no_change", None
        line = json.dumps({"label": label, "onset_time": onset}) + "\n"
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
