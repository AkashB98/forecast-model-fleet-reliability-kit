"""Deterministic synthetic forecast fleet, seed 42.

24 fictional forecast models across 6 segments. Each model emits weekly
forecast-vs-actual pairs: a 52-week clean baseline window (used to set
the model's reference error scale) followed by a 64-week monitoring
window. Three monitoring-window cases are planted:

- M07  bias creep      -- signed error mean ramps linearly from 0 to
                          +1.8 sigma over the monitoring window.
- M15  level shift     -- signed error mean jumps by +2.5 sigma at the
                          monitoring midpoint and stays there.
- M19  noisy, unbiased -- error standard deviation is multiplied by 2.5
                          for the whole monitoring window; the mean
                          stays at zero. This is the negative control
                          for bias: it must be flagged for variance,
                          never for bias.

The other 21 models stay clean (zero-mean, constant-variance errors)
for the whole stream. Fictional models and data only. Stdlib only.
"""
from __future__ import annotations

import math
import random

SEED = 42
SEGMENTS = ["apparel", "electronics", "grocery", "home", "pharmacy", "seasonal"]
MODELS_PER_SEGMENT = 4
BASELINE_WEEKS = 52
MONITOR_WEEKS = 64

CREEP_MAX_SIGMA = 1.8
SHIFT_SIGMA = 2.5
SHIFT_AT = MONITOR_WEEKS // 2
NOISE_MULT = 2.5

PLANTED = {
    "M07": "bias_creep",
    "M15": "level_shift",
    "M19": "noisy_unbiased",
}


def model_specs():
    specs = []
    for i in range(len(SEGMENTS) * MODELS_PER_SEGMENT):
        model_id = f"M{i + 1:02d}"
        specs.append({
            "model_id": model_id,
            "segment": SEGMENTS[i // MODELS_PER_SEGMENT],
            "base_level": 80.0 + 15.0 * (i % 6) + 5.0 * (i // 6),
            "sigma_true": 3.0 + 0.5 * (i % 4),
            "planted": PLANTED.get(model_id),
        })
    return specs


def _forecast(spec, week_index):
    phase = 0.35 * (int(spec["model_id"][1:]) - 1)
    seasonal = 1.0 + 0.06 * math.sin(2.0 * math.pi * week_index / 52.0 + phase)
    return round(spec["base_level"] * seasonal, 4)


def _model_stream(spec, seed):
    rng = random.Random(seed + 1000 * int(spec["model_id"][1:]))
    sigma = spec["sigma_true"]
    kind = spec["planted"]
    rows = []
    week = 0
    for phase_name, n_weeks in (("baseline", BASELINE_WEEKS),
                                ("monitor", MONITOR_WEEKS)):
        for t in range(n_weeks):
            if phase_name == "baseline":
                error = rng.gauss(0.0, sigma)
            elif kind == "bias_creep":
                ramp = CREEP_MAX_SIGMA * sigma * (t + 1) / MONITOR_WEEKS
                error = rng.gauss(ramp, sigma)
            elif kind == "level_shift":
                shift = SHIFT_SIGMA * sigma if t >= SHIFT_AT else 0.0
                error = rng.gauss(shift, sigma)
            elif kind == "noisy_unbiased":
                error = rng.gauss(0.0, sigma * NOISE_MULT)
            else:
                error = rng.gauss(0.0, sigma)
            error = round(error, 4)
            forecast = _forecast(spec, week)
            rows.append({
                "week": week + 1,
                "phase": phase_name,
                "forecast": forecast,
                "actual": round(forecast + error, 4),
                "error": error,
            })
            week += 1
    return rows


def generate_fleet(seed=SEED):
    """The canonical fleet (deterministic). Returns {"models": [...]}."""
    models = []
    for spec in model_specs():
        rows = _model_stream(spec, seed)
        models.append({
            "model_id": spec["model_id"],
            "segment": spec["segment"],
            "sigma_true": spec["sigma_true"],
            "planted": spec["planted"],
            "baseline": [r for r in rows if r["phase"] == "baseline"],
            "monitor": [r for r in rows if r["phase"] == "monitor"],
        })
    return {"models": models}


def errors_of(rows):
    return [float(r["error"]) for r in rows]
