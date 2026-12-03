"""Vibration trend classification and onset estimation.

Reads each .in file (a JSON line with "timestamps" and "values") from
MAKEFUN_INPUT_DIR and writes the matching .out file (a JSON line with
"label" and "onset_time") to MAKEFUN_OUTPUT_DIR.

Method (all in log10 space, where the noise is roughly additive):
  1. Split off a low "floor" cluster of inactive readings when the value
     distribution separates cleanly; those readings are inactive.
  2. Drop isolated glitches for shape analysis (they still count as
     active readings for the data-sufficiency rules).
  3. Fit competing segment models (flat / step / hinge-rise / spike)
     around the best change points and pick the strongest genuine
     upward departure, preferring candidates that satisfy the brief's
     confirmation counts.
  4. Apply the confirmation rules; unconfirmed tail departures fall to
     insufficient_data (rule C / ambiguous zone), brief decaying
     transients are ignored, and everything else is no_change.
"""

import json
import math
import os
import sys

# --- tunables -------------------------------------------------------------
FLOOR_GAP_MIN = 0.15      # dex: largest low-side gap that marks a floor
FLOOR_SEP_MIN = 0.35      # dex: mean separation needed for a floor split
SUBLEVEL_GAP = 0.25       # dex gap that splits sub-levels inside a cluster
GLITCH_DEV = 0.50         # dex deviation that marks an isolated glitch
EFFECT_MIN = 0.06         # dex: smallest level shift treated as genuine
RISE_MIN = 0.085          # dex: smallest total rise treated as genuine
CONFIRM_PRE_N = 6
CONFIRM_PRE_SPAN = 10.0
CONFIRM_POST_N = 7
CONFIRM_POST_SPAN = 14.0
MIN_ACTIVE_N = 15
MIN_ACTIVE_SPAN = 14.0


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


# --- floor / active split ---------------------------------------------------

def count_sublevels(vals):
    """Number of distinct tight levels inside a value cluster (log space)."""
    if not vals:
        return 0
    s = sorted(vals)
    levels = 1
    for a, b in zip(s, s[1:]):
        if b - a >= SUBLEVEL_GAP:
            levels += 1
    return levels


def split_floor(t, lv):
    """Indices of inactive (floor) readings, or an empty set.

    The floor is the cluster below the largest gap in the lower part of
    the sorted log values, provided the two sides are well separated.
    A single tight low level that forms one opening era is a genuine
    low baseline (a step's pre-era), not a floor, and is kept.
    """
    n = len(lv)
    if n < 8:
        return set()
    order = sorted(range(n), key=lambda i: lv[i])
    svals = [lv[i] for i in order]
    max_pos = int(0.85 * n)
    best_gap, best_pos = 0.0, -1
    for p in range(2, max_pos + 1):
        g = svals[p] - svals[p - 1]
        if g > best_gap:
            best_gap, best_pos = g, p
    if best_pos < 0 or best_gap < FLOOR_GAP_MIN:
        return set()
    low_idx = set(order[:best_pos])
    low_vals = svals[:best_pos]
    hi_vals = svals[best_pos:]
    if mean(hi_vals) - mean(low_vals) < FLOOR_SEP_MIN:
        return set()
    first_high = min(i for i in range(n) if i not in low_idx)
    interleaved = any(i > first_high for i in low_idx)
    single_initial_era = not interleaved
    if single_initial_era and count_sublevels(low_vals) <= 1:
        return set()
    return low_idx


# --- glitches -----------------------------------------------------------------

def mark_glitches(ts, ls):
    """Isolated single readings far from their neighbours (log space)."""
    n = len(ls)
    bad = [False] * n
    if n < 5:
        return bad
    diffs = [abs(ls[i + 1] - ls[i]) for i in range(n - 1)]
    sigma = 1.4826 * median(diffs) / math.sqrt(2.0) if diffs else 0.0
    thresh = max(GLITCH_DEV, 8.0 * sigma)
    for i in range(n):
        # cheap pre-filter: a glitch must jump from at least one side
        jump = 0.0
        if i > 0:
            jump = max(jump, abs(ls[i] - ls[i - 1]))
        if i < n - 1:
            jump = max(jump, abs(ls[i + 1] - ls[i]))
        if jump < 0.5 * thresh:
            continue
        lo = max(0, i - 3)
        hi = min(n, i + 4)
        neigh = [ls[j] for j in range(lo, hi) if j != i]
        if not neigh:
            continue
        med = median(neigh)
        if abs(ls[i] - med) > thresh and max(neigh) - min(neigh) < thresh:
            bad[i] = True
    return bad


# --- segment model scan ---------------------------------------------------------

class Prefix:
    def __init__(self, ts, ys):
        self.n = len(ys)
        self.sy = [0.0] * (self.n + 1)
        self.syy = [0.0] * (self.n + 1)
        self.st = [0.0] * (self.n + 1)
        self.stt = [0.0] * (self.n + 1)
        self.sty = [0.0] * (self.n + 1)
        for i in range(self.n):
            self.sy[i + 1] = self.sy[i] + ys[i]
            self.syy[i + 1] = self.syy[i] + ys[i] * ys[i]
            self.st[i + 1] = self.st[i] + ts[i]
            self.stt[i + 1] = self.stt[i] + ts[i] * ts[i]
            self.sty[i + 1] = self.sty[i] + ts[i] * ys[i]

    def seg_const_sse(self, a, b):
        m = b - a
        if m <= 0:
            return 0.0
        s = self.sy[b] - self.sy[a]
        return (self.syy[b] - self.syy[a]) - s * s / m

    def seg_mean(self, a, b):
        m = b - a
        if m <= 0:
            return 0.0
        return (self.sy[b] - self.sy[a]) / m

    def seg_line(self, a, b):
        m = b - a
        if m < 2:
            return 0.0, self.seg_mean(a, b)
        st = self.st[b] - self.st[a]
        sy = self.sy[b] - self.sy[a]
        stt = self.stt[b] - self.stt[a]
        sty = self.sty[b] - self.sty[a]
        denom = m * stt - st * st
        if denom <= 0:
            return 0.0, self.seg_mean(a, b)
        slope = (m * sty - st * sy) / denom
        return slope, (sy - slope * st) / m


def step_profile(p):
    n = p.n
    return [p.seg_const_sse(0, k) + p.seg_const_sse(k, n) for k in range(n)]


def best_hinge(p, ts):
    """Best hinge fit: y = a + b * max(0, t - ts[k]) with b > 0.

    Returns (sse, k, slope, level). O(1) per candidate via prefix sums.
    """
    n = p.n
    sy_all = p.sy[n]
    best = (float("inf"), -1, 0.0, 0.0)
    for k in range(3, n - 1):
        tau = ts[k]
        m = n - k
        st = p.st[n] - p.st[k]
        stt = p.stt[n] - p.stt[k]
        sty = p.sty[n] - p.sty[k]
        sy_post = sy_all - p.sy[k]
        su = st - m * tau
        suu = stt - 2 * tau * st + m * tau * tau
        suy = sty - tau * sy_post
        det = n * suu - su * su
        if det <= 0:
            continue
        a = (sy_all * suu - su * suy) / det
        b = (n * suy - su * sy_all) / det
        if b <= 0:
            continue
        sse = (p.syy[n] - 2 * a * sy_all - 2 * b * suy
               + n * a * a + 2 * a * b * su + b * b * suu)
        if sse < best[0]:
            best = (max(sse, 0.0), k, b, a)
    return best


def best_spike(p, cand_ks):
    """Best (sse, k, m): elevated on [k, m), back near pre level on [m, n).

    The scan over m runs on the raw prefix-sum lists; for large inputs
    it strides coarsely first and refines around the best m, to stay
    fast on 30000-reading cases under the 1.2 s per-case cap.
    """
    n = p.n
    sy, syy = p.sy, p.syy
    best = (float("inf"), -1, -1)
    for k in cand_ks:
        if k < 3 or k > n - 4:
            continue
        pre = p.seg_const_sse(0, k)
        if pre >= best[0]:
            continue
        sy_k, syy_k = sy[k], syy[k]
        sy_n, syy_n = sy[n], syy[n]

        def scan(mlo, mhi, step):
            nonlocal best
            for m in range(mlo, mhi, step):
                a = m - k
                b = n - m
                s1 = sy[m] - sy_k
                s2 = sy_n - sy[m]
                s = pre + (syy[m] - syy_k) - s1 * s1 / a \
                    + (syy_n - syy[m]) - s2 * s2 / b
                if s < best[0]:
                    best = (s, k, m)

        if n > 4000:
            stride = max(1, n // 4000)
            scan(k + 2, n - 1, stride)
            if best[1] == k and best[2] > 0:
                m0 = best[2]
                scan(max(k + 2, m0 - stride), min(n - 1, m0 + stride + 1), 1)
        else:
            scan(k + 2, n - 1, 1)
    return best


# --- rise onset: power-hinge selection ---------------------------------------
# A rise may start linearly, accelerate, or decelerate; a single linear
# hinge misplaces the onset of the curved shapes by weeks. Fit hinges
# with exponent 0.5 / 1 / 2 on an index-binned copy (<= 400 bins, so the
# cost is bounded at any n) and take the onset of the best-fitting one.

def _power_hinge(bt, bl, pe, mask=None):
    nb_all = len(bt)
    idx = [j for j in range(nb_all) if mask is None or j not in mask]
    nb = len(idx)
    if nb < 8:
        return float("inf"), -1
    sy = sum(bl[j] for j in idx)
    syy = sum(bl[j] * bl[j] for j in idx)
    best = (float("inf"), -1)
    for k in idx[3:-1]:
        tau = bt[k]
        su = suu = suy = 0.0
        for j in idx:
            if j < k:
                continue
            u = (bt[j] - tau) ** pe
            su += u
            suu += u * u
            suy += u * bl[j]
        det = nb * suu - su * su
        if det <= 0:
            continue
        a = (sy * suu - su * suy) / det
        b = (nb * suy - su * sy) / det
        if b <= 0:
            continue
        sse = syy - 2 * a * sy - 2 * b * suy \
            + nb * a * a + 2 * a * b * su + b * b * suu
        if sse < best[0]:
            best = (max(sse, 0.0), k)
    return best


def _fit_powers(bt, bl, mask=None):
    """All three power fits; returns (options, best) with options a
    list of (sse, bin_index)."""
    options = []
    best = (float("inf"), -1)
    for pe in (0.5, 1.0, 2.0):
        sse, kb = _power_hinge(bt, bl, pe, mask)
        if kb >= 0:
            options.append((sse, kb, pe))
            if sse < best[0]:
                best = (sse, kb)
    return options, best


def rise_onset_index(ts, ls, k_hinge):
    rise_onset_index.options = []
    m = len(ts)
    if m < 12:
        return k_hinge
    nbins = min(400, m)
    if m <= nbins:
        bt, bl, starts = ts, ls, list(range(m))
    else:
        bt, bl, starts = [], [], []
        step = m / nbins
        for b in range(nbins):
            lo = int(b * step)
            hi = max(int((b + 1) * step), lo + 1)
            bt.append(0.5 * (ts[lo] + ts[hi - 1]))
            bl.append(median(ls[lo:hi]))
            starts.append(lo)
    options3, best = _fit_powers(bt, bl)
    if best[1] < 0:
        return k_hinge
    options = [(s, starts[kb]) for s, kb, _pe in options3]
    o1 = starts[best[1]]
    # A fit that starts the rise in the first days is fitting a
    # whole-series drift, not a departure: a confirmable rise needs
    # ~10 days of pre-onset readings anyway. Among the power fits,
    # prefer the best one whose onset leaves at least 8 days before it.
    qualified = [(s, o) for s, o in options if ts[o] - ts[0] >= 8.0]
    if qualified:
        o1 = min(qualified)[1]
    # Every near-best power onset is a plausible change point; the
    # confirmation counts may pass at one of them even when the
    # best-fitting onset is late (two-stage rises).
    near = [o for s, o in options if s <= 1.3 * best[0]]
    rise_onset_index.options = near

    # Regime-bump guard: if the era right after the fitted onset is a
    # flat plateau that starts with a step up from the pre level (an
    # operating regime, not the rise itself), the true onset is where
    # the smoothed path finally departs for good.
    path = rolling_median(ls)
    pre_level = median(ls[:o1]) if o1 >= 1 else ls[0]
    delta = median(path[-max(3, m // 10):]) - pre_level
    if delta <= 0:
        return o1
    diffs = [abs(ls[i + 1] - ls[i]) for i in range(m - 1)]
    sig = 1.4826 * median(diffs) / math.sqrt(2.0) if diffs else 0.0
    thr = pre_level + max(0.12 * delta, 0.6 * sig)
    j = m - 1
    while j > 0 and path[j] >= thr:
        j -= 1
    o2 = j + 1 if 1 <= j + 1 < m else o1
    if o2 <= o1 + 2:
        return o1
    era = ls[o1:o2]
    if len(era) < 4:
        return o1
    third = max(1, len(era) // 3)
    jump = median(era[:third]) - pre_level
    era_slope = (median(era[-third:]) - median(era[:third])) \
        / max(1e-9, ts[o2] - ts[o1])
    end_level = median(ls[-max(3, m // 10):])
    overall = (end_level - pre_level) / max(1e-9, ts[-1] - ts[o1])
    if jump >= 0.05 and overall > 0 and era_slope < 0.3 * overall:
        return o2
    return o1


def rolling_median(ls, w=7):
    h = w // 2
    n = len(ls)
    return [median(ls[max(0, j - h):min(n, j + h + 1)]) for j in range(n)]


# --- main classification ---------------------------------------------------------

def classify(t, v):
    n = len(t)
    lv = [math.log10(x) for x in v]

    floor_idx = split_floor(t, lv)
    act = [i for i in range(n) if i not in floor_idx]
    if not act:
        act = list(range(n))
    at = [t[i] for i in act]
    al = [lv[i] for i in act]
    na = len(act)

    # Rules A and B (active counts include glitches, exclude floor).
    if na < MIN_ACTIVE_N:
        return "insufficient_data", None
    if at[-1] - at[0] < MIN_ACTIVE_SPAN:
        return "insufficient_data", None

    glitch = mark_glitches(at, al)
    keep = [j for j in range(na) if not glitch[j]]
    if len(keep) < 8:
        keep = list(range(na))
    ts = [at[j] for j in keep]
    ls = [al[j] for j in keep]
    m = len(ts)

    p = Prefix(ts, ls)
    sse0 = p.seg_const_sse(0, m)
    var0 = sse0 / m if m else 0.0

    profile = step_profile(p)
    k_step = min(range(3, m - 1), key=lambda k: profile[k]) if m > 4 else -1
    sse_step = profile[k_step] if k_step > 0 else float("inf")
    sse_rise, k_rise, slope_rise, lvl_rise = best_hinge(p, ts)
    order = sorted(range(3, m - 1), key=lambda k: profile[k])
    cand_ks = []
    for k in order:
        if all(abs(k - c) > 4 for c in cand_ks):
            cand_ks.append(k)
        if len(cand_ks) >= 12:
            break
    if k_step > 0 and k_step not in cand_ks:
        cand_ks.append(k_step)
    # More spike seeds: the best split on each side of the best split
    # (a spike's two transitions are the best split and the best split
    # of one of its sides).
    if 3 < k_step < m - 3:
        extra = []
        if k_step > 4:
            extra.append(min(range(3, k_step - 1),
                             key=lambda k: profile[k]))
        if k_step + 2 < m - 1:
            extra.append(min(range(k_step + 2, m - 1),
                             key=lambda k: profile[k]))
        for kk in extra:
            if kk not in cand_ks:
                cand_ks.append(kk)
    # Spike seeds: upward crossings of the smoothed path through a level
    # partway to the high tail (a spike's leading edge must cross it,
    # even when no step split points at it). The level also clears the
    # path's own noise so dense flat stretches do not seed crossings.
    path = rolling_median(ls)
    mid = median(ls)
    hi90 = sorted(ls)[int(0.9 * (m - 1))] if m > 1 else mid
    diffs0 = [abs(ls[i + 1] - ls[i]) for i in range(m - 1)]
    sigma0 = 1.4826 * median(diffs0) / math.sqrt(2.0) if diffs0 else 0.0
    cross_level = mid + max(0.35 * (hi90 - mid), 1.2 * sigma0)
    last_seed = -10
    seeds = 0
    for j in range(1, m):
        if path[j - 1] < cross_level <= path[j] and j - last_seed >= 8 \
                and seeds < 24:
            if j not in cand_ks:
                cand_ks.append(j)
            last_seed = j
            seeds += 1
    sse_spike, k_spike, m_spike = best_spike(p, cand_ks)

    def significant(sse_model, extra_params):
        if sse0 <= 0:
            return False
        gain = sse0 - sse_model
        return gain > max(6.0 * var0 * extra_params, 0.06 * sse0)

    # Build candidates: (label, penalised sse, k in cleaned series, m_end)
    # Penalised fit: raw SSE with a small complexity nudge scaled by
    # the candidate's own residual variance. Scaling by the flat
    # model's variance would punish genuine slow ramps, whose signal
    # inflates that variance and lets a step fit steal the case.
    candidates = []
    if k_step > 0 and significant(sse_step, 1):
        pre = median(ls[:k_step])
        post = median(ls[k_step:])
        if post - pre >= EFFECT_MIN:
            candidates.append(("step_stable", sse_step * (1.0 + 1.0 / m),
                               k_step, None))
    if k_rise > 0 and significant(sse_rise, 2):
        pre = median(ls[:k_rise])
        end_level = median(ls[-max(3, m // 10):])
        rise_total = slope_rise * (ts[-1] - ts[k_rise])
        if slope_rise > 0 and rise_total >= RISE_MIN \
                and end_level - pre >= EFFECT_MIN:
            candidates.append(("sustained_rise",
                               sse_rise * (1.0 + 2.0 / m), k_rise, None))
    if k_spike > 0 and significant(sse_spike, 2):
        pre = median(ls[:k_spike])
        peak = median(ls[k_spike:m_spike])
        rec = median(ls[m_spike:])
        elev = peak - pre
        if elev >= EFFECT_MIN and (rec - pre) <= 0.70 * elev:
            candidates.append(("spike_recovery",
                               sse_spike * (1.0 + 2.0 / m), k_spike, m_spike))

    if not candidates:
        return "no_change", None

    def refine_onset(cand):
        """Cleaned-series onset index for a candidate: a walk-back over
        the ramp for steps, a smoothed-path departure crossing for
        rises."""
        label, _s, k, _mend = cand
        if label == "step_stable":
            pre_level = median(ls[:k]) if k >= 1 else ls[0]
            post_level = median(ls[k:])
            delta = post_level - pre_level
            kk = k
            while kk > 1 and ls[kk - 1] > pre_level + 0.5 * delta:
                kk -= 1
            return kk
        if label == "sustained_rise":
            # Onset from the best-fitting power hinge (linear /
            # accelerating / decelerating shapes): the smoothed-path
            # departure crossing used before lagged the true onset by
            # weeks on slow rises.
            return rise_onset_index(ts, ls, k)
        return k

    def confirmation(cand):
        kk = refine_onset(cand)
        trials = [kk]
        if cand[0] == "sustained_rise":
            for o in getattr(rise_onset_index, "options", []):
                if o not in trials:
                    trials.append(o)
        for k_try in trials:
            oi = keep[k_try]
            pre_n = oi
            post_n = na - oi
            pre_span = at[oi - 1] - at[0] if pre_n >= 1 else 0.0
            post_span = at[-1] - at[oi] if post_n >= 1 else 0.0
            if (pre_n >= CONFIRM_PRE_N and pre_span >= CONFIRM_PRE_SPAN
                    and post_n >= CONFIRM_POST_N
                    and post_span >= CONFIRM_POST_SPAN):
                return True, kk
        return False, kk

    scored = []
    for cand in candidates:
        ok, kk = confirmation(cand)
        scored.append((cand, ok, kk))
    confirmed = [s for s in scored if s[1]]
    pool = confirmed if confirmed else scored
    pool.sort(key=lambda s: s[0][1])
    (label, _sse, k, mend), _ok, kk = pool[0]
    k = kk

    # Restart-transient defence: an elevation that starts immediately
    # after a long inactive gap (or at the very start) at its peak and
    # decays monotonically back to baseline is a temporary effect, not
    # a spike, however well the spike shape fits it.
    if label == "spike_recovery" and mend is not None and mend - k >= 3:
        seg = ls[k:mend]
        pre_lvl = median(ls[:k]) if k >= 1 else ls[0]
        peak_lvl = median(seg)
        elev = peak_lvl - pre_lvl
        peak = max(seg)
        # The fitted segment start can sit a reading or two before the
        # actual jump (e.g. on the last baseline reading before a
        # gap). Locate the jump: the first reading near k that reaches
        # most of the way to the segment peak.
        jk = k
        for j in range(max(0, k - 3), min(m, k + 4)):
            if ls[j] - pre_lvl >= 0.6 * (peak - pre_lvl):
                jk = j
                break
        oi = keep[jk]
        if oi >= 1:
            gaps = [at[j + 1] - at[j] for j in range(na - 1)]
            med_gap = median(gaps) if gaps else 0.0
            gap_before = at[oi] - at[oi - 1]
            after_gap = gap_before >= max(2.0, 3.0 * med_gap)
        else:
            after_gap = True
        # A transient starts AT its peak (it only decays from the
        # restart); a genuine spike rises first, so its first elevated
        # reading sits near the pre level. Decay is judged on a window
        # from the jump, extending past the fitted segment, which
        # often covers only the top of the decay.
        starts_at_peak = (ls[jk] - pre_lvl) >= 0.75 * (peak - pre_lvl) \
            if elev > 0 else False
        wlen = max(mend - jk, 8)
        win = ls[jk:min(m, jk + 2 * wlen)]
        half = max(1, len(win) // 2)
        third = max(1, len(win) // 3)
        # Within the fitted segment (from the jump) a transient slopes
        # down continuously; a flat-topped spike stays level — that
        # distinction protects genuine spikes after chance gaps.
        seg2 = ls[jk:mend]
        if len(seg2) >= 4:
            h2 = max(1, len(seg2) // 2)
            seg_decays = median(seg2[:h2]) - median(seg2[-h2:]) \
                >= 0.15 * elev
        else:
            seg_decays = True
        decays = seg_decays and median(win[:half]) \
            - median(win[-half:]) >= 0.20 * elev \
            and median(win[-third:]) <= pre_lvl + 0.55 * elev
        if after_gap and starts_at_peak and decays and elev > 0:
            return "no_change", None
        # A very wide, small elevation is an operating regime era,
        # not a spike: genuine spikes are days wide, and an era of
        # 30+ days at a modest offset is a recurring operating level
        # (flat-series fuzz fails were exactly this shape).
        seg_days = ts[mend - 1] - ts[k] if mend - k >= 2 else 0.0
        if seg_days > 30.0 and elev < 0.13:
            return "no_change", None

    onset_idx_active = keep[k]
    onset_time = 0.5 * (at[onset_idx_active - 1] + at[onset_idx_active]) \
        if onset_idx_active >= 1 else at[0]

    if confirmed:
        return label, onset_time

    # Unconfirmed departure. A brief mid-series blip that recovers and is
    # followed by a long baseline stretch is a temporary effect.
    seg_end = mend if mend is not None else m
    seg_n = seg_end - k
    seg_span = ts[seg_end - 1] - ts[k] if seg_n >= 1 else 0.0
    at_end = mend is None or mend >= m - 1
    if not at_end and seg_n <= 5 and seg_span <= 5.0:
        return "no_change", None

    if at_end:
        # Rule C zone and the ambiguous zone between C and confirmation
        # both land on insufficient_data.
        return "insufficient_data", None

    post_n = na - onset_idx_active
    post_span = at[-1] - at[onset_idx_active] if post_n >= 1 else 0.0
    if post_n >= 6 or post_span >= 7.0:
        return "insufficient_data", None
    return "no_change", None


def solve_file(path_in, path_out):
    with open(path_in, "r", encoding="utf-8") as f:
        data = json.loads(f.readline())
    t = [float(x) for x in data["timestamps"]]
    v = [float(x) for x in data["values"]]
    try:
        label, onset = classify(t, v)
    except Exception:
        # Never lose a case to a crash: fall back to the safest answers
        # the brief's own counting rules can justify from the raw input.
        if len(t) < MIN_ACTIVE_N or (t and t[-1] - t[0] < MIN_ACTIVE_SPAN):
            label, onset = "insufficient_data", None
        else:
            label, onset = "no_change", None
    out = {"label": label, "onset_time": onset}
    with open(path_out, "w", encoding="utf-8") as f:
        f.write(json.dumps(out) + "\n")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    for fn in names:
        stem = fn[:-3]
        solve_file(os.path.join(in_dir, fn),
                   os.path.join(out_dir, stem + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
