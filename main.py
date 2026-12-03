"""Vibration trend classification and onset estimation.

Reads a JSON line {"timestamps": [...], "values": [...]} from a .in file in
MAKEFUN_INPUT_DIR (default /input) and writes {"label": ..., "onset_time": ...}
to the matching .out file in MAKEFUN_OUTPUT_DIR (default /output).

Pure Python 3 standard library, deterministic, no network, no randomness.

Method (all analysis in log10 space):
  1. Separate inactive "floor" readings (a low cluster split off by a large
     gap in sorted log values) from active readings.
  2. Remove isolated glitches (a reading far from the median of its neighbours).
  3. Apply the insufficient-data rules A (too few active readings) and B
     (active span too short).
  4. Scan for a sustained upward level shift with a robust windowed
     median test; classify the post-onset shape as sustained_rise /
     step_stable / spike_recovery, ignoring brief decaying restart
     transients. Estimate onset from the shape (line intersection for a
     rise, transition midpoint for a step/spike).
  5. If no confirmed change, apply rule C (a short elevated tail only) and
     otherwise report no_change.
"""

import json
import math
import os
import sys

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")

# --- small robust helpers -------------------------------------------------

def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def mad_sigma(vals):
    """Robust per-reading noise scale from first differences."""
    if len(vals) < 3:
        return 0.05
    d = [vals[i + 1] - vals[i] for i in range(len(vals) - 1)]
    med = median(d)
    mad = median([abs(x - med) for x in d])
    s = 1.4826 * mad / math.sqrt(2.0)
    if s < 0.015:
        s = 0.015
    if s > 0.15:
        s = 0.15
    return s


def rolling_median(vals, half=2):
    n = len(vals)
    out = []
    for i in range(n):
        lo = i - half
        if lo < 0:
            lo = 0
        hi = i + half + 1
        if hi > n:
            hi = n
        out.append(median(vals[lo:hi]))
    return out


# --- stage 1: floor separation --------------------------------------------

def _accept_floor(y, t, low, high):
    """Accept a low/high split as floor vs active, or return False."""
    if not low or not high:
        return False
    low_max_val = 10.0 ** max(y[i] for i in low)
    frac = len(low) / float(len(y))
    overlap = (max(t[i] for i in low) > min(t[i] for i in high)
               and min(t[i] for i in low) < max(t[i] for i in high))
    return low_max_val <= 0.22 or frac <= 0.10 or overlap


def _two_means_floor(y, t):
    """Fallback floor split by 1-D 2-means on log values.

    Needed when intermediate values bridge the gap between the floor
    cluster and the active values, so no single large sorted gap exists.
    Stricter absolute-level bar than the gap cut.
    """
    n = len(y)
    if n < 8:
        return set()
    lo, hi = min(y), max(y)
    if hi - lo < 0.3:
        return set()
    # cluster on a subsample when large, then assign every reading
    step = max(1, n // 2000)
    sub = y[::step]
    m = len(sub)
    c0, c1 = lo, hi
    assign = [0] * m
    for _ in range(100):
        changed = False
        for i, v in enumerate(sub):
            a = 0 if abs(v - c0) <= abs(v - c1) else 1
            if a != assign[i]:
                assign[i] = a
                changed = True
        if not changed:
            break
        s0 = [sub[i] for i in range(m) if assign[i] == 0]
        s1 = [sub[i] for i in range(m) if assign[i] == 1]
        if not s0 or not s1:
            return set()
        c0 = sum(s0) / len(s0)
        c1 = sum(s1) / len(s1)
    assign = [0 if abs(v - c0) <= abs(v - c1) else 1 for v in y]
    if c0 > c1:
        c0, c1 = c1, c0
        assign = [1 - a for a in assign]
    if c1 - c0 < 0.3:
        return set()
    low = [i for i in range(n) if assign[i] == 0]
    high = [i for i in range(n) if assign[i] == 1]
    if not low or not high:
        return set()
    if 10.0 ** max(y[i] for i in low) > 0.18:
        return set()
    if len(low) / float(n) > 0.10 and not (
            max(t[i] for i in low) > min(t[i] for i in high)
            and min(t[i] for i in low) < max(t[i] for i in high)):
        return set()
    return set(low)


def floor_cut(y, t):
    """Return a set of indices judged to be inactive floor readings.

    The floor forms a low cluster separated from the active values by a
    large gap in sorted log space.  Accept the split only when the low
    cluster looks like a floor: its values are absolutely low, or it is a
    small minority (isolated dips), or its readings interleave in time with
    the higher readings (a floor block the series returns from).
    """
    n = len(y)
    if n < 8:
        return set()
    ys = sorted(y)
    best_gap = -1.0
    best_i = -1
    for i in range(n - 1):
        if i + 1 > 0.6 * n:
            break
        if n - (i + 1) < 5:
            break
        g = ys[i + 1] - ys[i]
        if g > best_gap:
            best_gap = g
            best_i = i
    if best_gap >= 0.30 and best_i >= 0:
        cut = 0.5 * (ys[best_i] + ys[best_i + 1])
        low = [i for i, v in enumerate(y) if v <= cut]
        high = [i for i, v in enumerate(y) if v > cut]
        if _accept_floor(y, t, low, high):
            return set(low)
    return _two_means_floor(y, t)


# --- stage 2: glitch removal (for analysis; glitches still count as
# --- active readings for rules A/B) ----------------------------------------

def glitch_mask(y):
    """Isolated readings far from their neighbours.

    A glitch jumps away from the previous reading and back to the next
    one, so a cheap two-sided jump test pre-filters candidates and the
    neighbour-median test runs only on those (keeps this linear-time
    on the largest inputs).  A step's first reading jumps only on one
    side, so it is never a candidate.
    """
    n = len(y)
    bad = [False] * n
    for i in range(1, n - 1):
        if abs(y[i] - y[i - 1]) > 0.3 and abs(y[i] - y[i + 1]) > 0.3:
            neigh = []
            for j in range(max(0, i - 3), min(n, i + 4)):
                if j != i:
                    neigh.append(y[j])
            if len(neigh) >= 3 and abs(y[i] - median(neigh)) > 0.5:
                bad[i] = True
    return bad


# --- stage 4: change scan ---------------------------------------------------

def scan_change(tc, yc, sigma, w=10):
    """Best sustained upward shift by a windowed median test.

    Returns (z, diff, j) or None.  j is the split index in the clean series.
    """
    n = len(yc)
    best = None
    need = 5 if w <= 5 else 6
    stride = 2 if n > 2000 else 1
    for j in range(need, n - need + 1, stride):
        pre = yc[max(0, j - w):j]
        post = yc[j:j + w]
        if len(pre) < need or len(post) < need:
            continue
        d = median(post) - median(pre)
        if d <= 0:
            continue
        se = 1.2533 * sigma * math.sqrt(1.0 / len(pre) + 1.0 / len(post))
        z = d / se if se > 0 else 0.0
        if best is None or z > best[0]:
            best = (z, d, j)
    return best


def _pct(xs, q):
    s = sorted(xs)
    if not s:
        return 0.0
    i = q * (len(s) - 1)
    lo = int(i)
    hi = min(lo + 1, len(s) - 1)
    f = i - lo
    return s[lo] * (1.0 - f) + s[hi] * f


def _half_slope(vals, ts):
    """Robust slope (per day) from the medians of the two halves."""
    m = len(vals)
    h = m // 2
    if h < 1 or m - h < 1:
        return 0.0
    dt = median(ts[h:]) - median(ts[:h])
    if dt <= 0:
        return 0.0
    return (median(vals[h:]) - median(vals[:h])) / dt


def classify_and_onset(tc, yc, j, sigma, t_raw_lo, t_raw_hi):
    """Given a candidate split j, classify the shape and estimate onset.

    Returns (label, onset) or None when the candidate is a transient that
    should be ignored (caller then re-scans without that segment).

    The scan's split j sits at the transition for a step/spike (the first
    split whose post window is fully at the new level).  The elevated
    segment around j decides spike vs step/rise: a spike's segment ends
    and the level returns toward baseline; a step's or rise's segment
    runs to the end of the series.  A rise spreads its climb over the
    post-onset span; a step concentrates it into a short transition.
    A rise's onset is a kink (a slope change), found by comparing the
    local slope before and after each candidate point.
    """
    n = len(yc)
    delta = max(0.055, 3.0 * sigma)
    # baseline: low percentile of the series start (resists an early
    # restart transient, which inflates a plain median)
    l0 = _pct(yc[:20], 0.40)
    sm = rolling_median(yc, 2)

    # elevated segment around the split, from raw values (a rolling
    # median lags a sharp edge)
    s0 = None
    for i in range(max(0, j - 5), min(n, j + 6)):
        if yc[i] > l0 + delta:
            s0 = i
            break
    if s0 is None:
        s0 = j
    e0 = s0
    below = 0
    for i in range(s0 + 1, n):
        if yc[i] > l0 + delta:
            e0 = i
            below = 0
        else:
            below += 1
            if below >= 3 or tc[i] - tc[e0] > 10.0:
                break
    seg = yc[s0:e0 + 1]
    seg_t = tc[s0:e0 + 1]

    # does the segment end with room to see a recovery?
    seg_ends = (n - 1 - e0 >= 5) and (tc[-1] - tc[e0] >= 7.0)
    if seg_ends and len(seg) >= 3:
        post_seg = yc[e0 + 1:]
        pre_seg = yc[max(0, s0 - 10):s0]
        if len(pre_seg) >= 5 and len(post_seg) >= 5:
            pre_med = median(pre_seg)
            late_med = median(post_seg)
            rec_diff = late_med - pre_med
            rec_se = 1.2533 * sigma * math.sqrt(1.0 / len(pre_seg)
                                                + 1.0 / len(post_seg))
            rec_z = rec_diff / rec_se if rec_se > 0 else 0.0
            peak = _pct(seg, 0.90)
            halfway = ((peak - late_med) > 0.5 * (peak - pre_med)
                       and (peak - pre_med) > delta)
            if rec_z < 3.5 or rec_diff < 0.03 or halfway:
                dur = seg_t[-1] - seg_t[0]
                # a spike is brief; a long elevation that only looks
                # recovered because the level drifted down is a step
                if len(seg) >= 3 and 1.0 <= dur <= 14.0 \
                        and peak - l0 >= max(delta, 0.18):
                    # transient? a restart transient decays back over
                    # the segment itself; a genuine spike stays up.
                    half = len(seg) // 2
                    first_half = median(seg[:half]) if half else seg[0]
                    second_half = median(seg[half:]) if half else seg[-1]
                    dt_seg = (median(seg_t[half:]) - median(seg_t[:half])
                              if half else 0.0)
                    decay_slope = ((second_half - first_half) / dt_seg
                                   if dt_seg > 0 else 0.0)
                    decaying = (decay_slope < -0.015
                                and seg[-1] < l0 + delta)
                    if decaying and dur < 4.0:
                        return None  # restart transient: ignore
                    onset = (0.5 * (tc[s0 - 1] + tc[s0])
                             if s0 > 0 else tc[s0])
                    return ("spike_recovery", onset)
                # elevated and recovered, but too small to be a spike:
                # a cycle bump, not a change
                return None

    # still elevated at the end: rise or step.  Decide by how the
    # departure is spread over time: a step concentrates its rise
    # into a short transition, a sustained rise spreads it out.
    # The kink search localises a gradual onset; the scan split
    # localises an abrupt one.
    w = 25
    best_k = None
    best_score = -1e9
    kstride = 2 if n > 2000 else 1
    for k in range(12, min(j + 6, n - w), kstride):
        b0 = yc[max(0, k - 10):k]
        b1 = yc[k:k + w]
        if len(b0) < 8 or len(b1) < 12:
            continue
        if median(b1) < l0 + 0.5 * delta:
            continue
        if median(yc[max(0, k - w):k]) > l0 + 2.0 * delta:
            continue
        s_after = _half_slope(b1, tc[k:k + w])
        s_before = _half_slope(b0, tc[max(0, k - 10):k])
        score = s_after - abs(s_before)
        if score > best_score:
            best_score = score
            best_k = k
    kink_time = None
    if best_k is not None and best_score > 0.008:
        kink_time = 0.5 * (tc[best_k - 1] + tc[best_k])
    split_time = 0.5 * (tc[j - 1] + tc[j]) if j > 0 else tc[j]
    onset_est = kink_time if kink_time is not None else split_time
    # concentration of the rise: how much of the post-onset span the
    # 10%-to-90% climb takes (smoothed levels)
    l1 = median(yc[-10:])
    total = l1 - l0
    if total <= 0:
        return ("step_stable", split_time)
    t10 = None
    t90 = None
    for i in range(n):
        if tc[i] < onset_est:
            continue
        if t10 is None and sm[i] > l0 + 0.1 * total:
            t10 = tc[i]
        if t90 is None and sm[i] > l0 + 0.9 * total:
            t90 = tc[i]
            break
    if t10 is None:
        t10 = onset_est
    if t90 is None:
        t90 = tc[-1]
    span = tc[-1] - onset_est
    concentrated = (span > 0 and (t90 - t10) < 0.35 * span)
    if not concentrated and kink_time is not None:
        return ("sustained_rise", kink_time)
    if not concentrated:
        return ("sustained_rise", split_time)
    # step: refine to the sharpest local jump near the split
    best_m = j
    best_d = -1.0
    for mm in range(max(1, j - 3), min(n - 4, j + 4)):
        d = median(yc[mm:mm + 5]) - median(yc[mm - 5:mm])
        if d > best_d:
            best_d = d
            best_m = mm
    return ("step_stable", 0.5 * (tc[best_m - 1] + tc[best_m]))


def confirmed(tc, yc, onset):
    """Confirmation criteria from the brief, on the clean series."""
    pre = [i for i in range(len(tc)) if tc[i] < onset]
    post = [i for i in range(len(tc)) if tc[i] >= onset]
    if len(pre) < 6 or len(post) < 7:
        return False
    if tc[pre[-1]] - tc[pre[0]] < 10.0:
        return False
    if tc[post[-1]] - tc[post[0]] < 14.0:
        return False
    return True


def rule_c(t_act, y_act, glitch_act, sigma):
    """Rule C: a short elevated tail only, at the very end.

    t_act / y_act are the active (non-floor) readings; glitch_act marks
    glitches among them.  Returns True when rule C says insufficient_data.
    """
    n = len(y_act)
    if n < 15:
        return False
    clean_y = [y_act[i] for i in range(n) if not glitch_act[i]]
    if len(clean_y) < 10:
        return False
    l0 = median(clean_y[:10])
    delta = max(0.10, 2.5 * sigma)
    # trailing run of elevated clean readings (by clean index order)
    idx = [i for i in range(n) if not glitch_act[i]]
    k = 0
    run = []
    for p in range(len(idx) - 1, -1, -1):
        i = idx[p]
        if y_act[i] > l0 + delta:
            run.append(i)
            k += 1
        else:
            break
    if k < 2 or k > 5:
        return False
    run = run[::-1]
    first_tail_t = t_act[run[0]]
    # last pre-departure active timestamp (full active set, glitches kept)
    pre = [t_act[i] for i in range(n) if t_act[i] < first_tail_t]
    if not pre:
        return False
    last_pre_t = pre[-1]
    mid = 0.5 * (last_pre_t + first_tail_t)
    if t_act[-1] - mid >= 7.0:
        return False
    # exclusions: decaying restart transient
    tail_vals = [y_act[i] for i in run]
    if len(tail_vals) >= 3 and tail_vals[-1] < tail_vals[0] - 0.05:
        return False
    # return to an earlier high regime: the tail level matches an earlier
    # sustained high level (median of any earlier 5-reading window)
    tail_level = median(tail_vals)
    for s in range(0, max(0, len(idx) - 5)):
        w = [y_act[idx[q]] for q in range(s, min(len(idx), s + 5))]
        if len(w) >= 4 and abs(median(w) - tail_level) < delta:
            return False
    return True


def solve(t, v):
    n = len(t)
    y = [math.log10(x) for x in v]

    floor = floor_cut(y, t)
    act_idx = [i for i in range(n) if i not in floor]
    if len(act_idx) < 15:
        return ("insufficient_data", None)
    t_act = [t[i] for i in act_idx]
    y_act = [y[i] for i in act_idx]
    if t_act[-1] - t_act[0] < 14.0:
        return ("insufficient_data", None)

    # glitches (analysis only; they still count as active above)
    bad = glitch_mask(y_act)
    clean_idx = [k for k in range(len(act_idx)) if not bad[k]]
    if len(clean_idx) >= 15:
        tc = [t_act[k] for k in clean_idx]
        yc = [y_act[k] for k in clean_idx]
    else:
        tc, yc = t_act, y_act
    sigma = mad_sigma(yc)
    t_lo, t_hi = t[0], t[-1]

    # detect changes, skipping brief decaying transients (max 3 rounds)
    masked = [False] * len(yc)
    for _ in range(3):
        idxs = [i for i in range(len(yc)) if not masked[i]]
        if len(idxs) < 15:
            break
        sub_t = [tc[i] for i in idxs]
        sub_y = [yc[i] for i in idxs]
        sig = mad_sigma(sub_y)
        best = scan_change(sub_t, sub_y, sig, 10)
        if best is None or best[0] < 4.5 or best[1] < 0.055:
            # short-event fallback: a brief spike is diluted by a
            # 10-reading window, so try a 5-reading window and demand
            # a larger elevation
            best5 = scan_change(sub_t, sub_y, sig, 5)
            if best5 is not None and best5[0] >= 5.0 and best5[1] >= 0.15:
                best = best5
            else:
                break
        z, diff, j = best
        res = classify_and_onset(sub_t, sub_y, j, sig, t_lo, t_hi)
        if res is None:
            # transient: mask its elevated stretch and re-scan
            sm = rolling_median(sub_y, 2)
            pre_level = median(sub_y[max(0, j - 15):j])
            delta = max(0.055, 3.0 * sig)
            lo_i = j
            while lo_i > 0 and sm[lo_i - 1] > pre_level + 0.5 * delta:
                lo_i -= 1
            hi_i = j
            while hi_i < len(sub_y) - 1 and sm[hi_i + 1] > pre_level + 0.5 * delta:
                hi_i += 1
            for p in range(lo_i, hi_i + 1):
                masked[idxs[p]] = True
            continue
        label, onset = res
        onset = min(max(onset, t_lo), t_hi)
        if confirmed(sub_t, sub_y, onset):
            return (label, onset)
        # Unconfirmed: the brief excludes ambiguous cases between a
        # confirmed change and rule C, so a candidate that cannot be
        # confirmed is most likely a spurious detection (a cycle or
        # noise); only a clear rule-C tail still says insufficient.
        break

    # no confirmed change: rule C tail check
    if rule_c(t_act, y_act, bad, sigma):
        return ("insufficient_data", None)
    return ("no_change", None)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    ins = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    os.makedirs(out_dir, exist_ok=True)
    for name in ins:
        stem = name[:-3]
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            data = json.load(fh)
        t = [float(x) for x in data["timestamps"]]
        v = [float(x) for x in data["values"]]
        label, onset = solve(t, v)
        if label in ("sustained_rise", "step_stable", "spike_recovery"):
            if onset is None:
                onset = t[len(t) // 2]
            onset = min(max(float(onset), t[0]), t[-1])
        else:
            onset = None
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(out) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
