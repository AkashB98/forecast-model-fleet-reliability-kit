"""Fleet monitoring: three error-based tests per model, Benjamini-Hochberg
false-alarm control per test family across the fleet, reliability tiers,
and a triage ranking.

Tests (all on the signed forecast error, actual - forecast; NO PSI or
any input-distribution statistic anywhere in this kit):

1. Bias -- two-sided CUSUM of the signed error against the zero target
   (forecast errors should be zero-mean). Statistic: the largest
   absolute standardized partial sum. Its p-value uses the reflection
   principle for Brownian motion, P(sup |W| > x) ~= 4 * P(Z > x),
   a stated normal-theory approximation.
2. Break -- change-point scan: for every split with at least
   MIN_SEGMENT weeks on each side, the two-sample z of the mean error
   before vs after the split, standardized by the baseline sigma.
   The reported p-value is Bonferroni-corrected over the candidate
   splits (declared, conservative).
3. Variance -- variance ratio on FIRST DIFFERENCES of the error.
   Differencing makes the ratio insensitive to slow bias ramps and to
   a single level jump (each moves at most a couple of differences),
   so a noisy-but-unbiased model is separated from a biased one.
   p-value: a z-test on log(ratio). For Gaussian errors the first
   differences form an MA(1) series with lag-1 correlation -1/2, which
   gives Var(log s^2) ~= 3 / L for L differences (the 3, not the iid 2,
   is exactly that correlation correction); the baseline window's own
   estimation noise is included the same way. Stated approximation.

Standardization note (important): the bias and break tests are
standardized by a difference-based noise scale estimated INSIDE the
monitoring window, sigma_hat = sqrt(var(first differences) / 2).
That scale is insensitive to bias ramps and level jumps, but it does
grow when the model's noise grows -- so a pure variance increase
cannot masquerade as bias or as a break. The baseline sigma is still
reported (sigma_ref) and anchors the variance ratio's denominator.

False-alarm control: Benjamini-Hochberg at q = Q is applied separately
within each test family across all 24 models (24 p-values per family,
72 tests in total). A model is alerted for a test only if that test's
p-value survives BH in its family.

Reliability tiers (a simple documented rule, not a scoring model):
  Tier 1 "act-now"  -- break alert (a level shift is the most urgent
                       and also explains any bias signal, so break is
                       the primary reason whenever it alerts)
  Tier 2 "degraded" -- bias alert, no break alert
  Tier 3 "watch"    -- variance-only alert
  Tier 4 "healthy"  -- no alert

Triage: alerted models first, by tier, then by primary-test p-value
(smallest first). The reason is always kept separate: bias vs break
vs variance is never merged into one score.
"""
from __future__ import annotations

import math

from generator import BASELINE_WEEKS, MONITOR_WEEKS, PLANTED, errors_of
from statsutil import mean, norm_sf, sample_std, sample_var

Q = 0.05
ALPHA_UNCORRECTED = 0.05
MIN_SEGMENT = 13

TESTS = ("bias", "break", "variance")


def _sig(x, digits=6):
    """Round to significant digits (keeps tiny p-values non-zero)."""
    if x == 0:
        return 0.0
    return float(f"{x:.{digits}g}")


def cusum_bias(errors, sigma_ref):
    """Two-sided CUSUM of signed errors against the zero target."""
    n = len(errors)
    scale = sigma_ref * math.sqrt(n)
    running = 0.0
    max_abs = 0.0
    argmax = -1
    direction = 0
    for k, e in enumerate(errors):
        running += e
        if abs(running) > max_abs:
            max_abs = abs(running)
            argmax = k
            direction = 1 if running > 0 else -1
    stat = max_abs / scale if scale else 0.0
    p_value = min(1.0, 4.0 * norm_sf(stat))
    return {"statistic": round(stat, 6), "p_value": _sig(p_value),
            "argmax_week": argmax + 1, "direction": direction}


def changepoint_break(errors, sigma_ref):
    """Max |two-sample z| over candidate split points (Bonferroni p)."""
    n = len(errors)
    prefix = [0.0]
    for e in errors:
        prefix.append(prefix[-1] + e)
    total = prefix[n]
    best_z = 0.0
    best_k = None
    candidates = 0
    for k in range(MIN_SEGMENT, n - MIN_SEGMENT + 1):
        candidates += 1
        mean_before = prefix[k] / k
        mean_after = (total - prefix[k]) / (n - k)
        se = sigma_ref * math.sqrt(1.0 / k + 1.0 / (n - k))
        z = abs(mean_before - mean_after) / se if se else 0.0
        if z > best_z:
            best_z = z
            best_k = k
    p_raw = 2.0 * norm_sf(best_z)
    p_value = min(1.0, p_raw * candidates)
    return {"statistic": round(best_z, 6), "p_value": _sig(p_value),
            "split_week": best_k, "candidates": candidates}


def _diff_var(errors):
    diffs = [errors[i + 1] - errors[i] for i in range(len(errors) - 1)]
    return sample_var(diffs), len(diffs)


def variance_ratio(monitor_errors, baseline_errors):
    """Variance ratio on first differences (monitor vs baseline).

    z-test on log(ratio); see the module docstring for the MA(1)
    variance-of-log-variance derivation (Var(log s^2) ~= 3 / L).
    """
    var_mon, n_mon = _diff_var(monitor_errors)
    var_base, n_base = _diff_var(baseline_errors)
    ratio = (var_mon / var_base) if var_base else 0.0
    if ratio <= 0:
        return {"statistic": round(ratio, 6), "p_value": 1.0, "z": 0.0}
    var_log = 3.0 / n_mon + 3.0 / n_base
    z = math.log(ratio) / math.sqrt(var_log)
    p_value = norm_sf(z)  # one-sided: excess variance only
    return {"statistic": round(ratio, 6), "p_value": _sig(p_value),
            "z": round(z, 6)}


def benjamini_hochberg(pairs, q=Q):
    """pairs: list of (key, p). Returns the set of rejected keys (BH)."""
    m = len(pairs)
    ordered = sorted(pairs, key=lambda kv: (kv[1], str(kv[0])))
    cutoff_rank = 0
    for rank, (_key, p) in enumerate(ordered, start=1):
        if p <= (rank / m) * q:
            cutoff_rank = rank
    return {key for key, _p in ordered[:cutoff_rank]}


def tier_for(alerted_tests):
    if "break" in alerted_tests:
        return (1, "act-now")
    if "bias" in alerted_tests:
        return (2, "degraded")
    if "variance" in alerted_tests:
        return (3, "watch")
    return (4, "healthy")


# Primary reason priority: break explains bias; variance stands alone.
_REASON_PRIORITY = ("break", "bias", "variance")


def monitor_model(model):
    baseline_errors = errors_of(model["baseline"])
    monitor_errors = errors_of(model["monitor"])
    sigma_ref = sample_std(baseline_errors)
    diff_var_mon, _ = _diff_var(monitor_errors)
    sigma_noise = math.sqrt(diff_var_mon / 2.0)
    bias = cusum_bias(monitor_errors, sigma_noise)
    brk = changepoint_break(monitor_errors, sigma_noise)
    var = variance_ratio(monitor_errors, baseline_errors)
    return {
        "model_id": model["model_id"],
        "segment": model["segment"],
        "planted": model["planted"],
        "sigma_ref": round(sigma_ref, 6),
        "sigma_noise": round(sigma_noise, 6),
        "mean_error": round(mean(monitor_errors), 6),
        "bias": bias,
        "break": brk,
        "variance": var,
    }


def build_fleet_report(fleet):
    details = [monitor_model(m) for m in fleet["models"]]

    alerted = {d["model_id"]: [] for d in details}
    for test in TESTS:
        pairs = [(d["model_id"], d[test]["p_value"]) for d in details]
        for model_id in benjamini_hochberg(pairs, q=Q):
            alerted[model_id].append(test)

    for d in details:
        tests_alerted = [t for t in TESTS if t in alerted[d["model_id"]]]
        d["tests_alerted"] = tests_alerted
        primary = next((t for t in _REASON_PRIORITY if t in tests_alerted), None)
        d["primary_reason"] = primary
        rank, label = tier_for(tests_alerted)
        d["tier"] = rank
        d["tier_label"] = label
        if primary is not None:
            d["primary_p_value"] = d[primary]["p_value"]
        else:
            d["primary_p_value"] = None

    triage = []
    for d in sorted((d for d in details if d["tests_alerted"]),
                    key=lambda d: (d["tier"], d["primary_p_value"], d["model_id"])):
        triage.append({
            "rank": len(triage) + 1,
            "model_id": d["model_id"],
            "segment": d["segment"],
            "tier": d["tier"],
            "tier_label": d["tier_label"],
            "primary_reason": d["primary_reason"],
            "tests_alerted": d["tests_alerted"],
            "primary_p_value": d["primary_p_value"],
        })

    alert_count = sum(len(v) for v in alerted.values())
    alerted_models = sorted(m for m, v in alerted.items() if v)
    planted_report = {}
    for model_id, kind in sorted(PLANTED.items()):
        d = next(x for x in details if x["model_id"] == model_id)
        planted_report[model_id] = {
            "kind": kind,
            "detected": bool(d["tests_alerted"]),
            "primary_reason": d["primary_reason"],
            "tests_alerted": d["tests_alerted"],
        }
    false_alert_models = [m for m in alerted_models if m not in PLANTED]

    n_models = len(details)
    return {
        "kit": "forecast-model-fleet-reliability-kit",
        "seed": 42,
        "models": n_models,
        "baseline_weeks": BASELINE_WEEKS,
        "monitor_weeks": MONITOR_WEEKS,
        "tests_per_model": len(TESTS),
        "total_tests": n_models * len(TESTS),
        "bh_q": Q,
        "expected_false_alerts_uncorrected": round(
            n_models * len(TESTS) * ALPHA_UNCORRECTED, 6),
        "expected_false_alerts_per_family": round(
            n_models * ALPHA_UNCORRECTED, 6),
        "bh_alert_count": alert_count,
        "bh_alerted_models": alerted_models,
        "false_alert_models": false_alert_models,
        "planted": planted_report,
        "triage": triage,
        "models_detail": details,
    }
