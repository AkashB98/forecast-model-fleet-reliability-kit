"""Golden evals for forecast-model-fleet-reliability-kit.

Deterministic: eval_report.json is byte-identical across runs
(no timestamps, no temp paths). Run: python3 evals/run_evals.py
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import threading
import urllib.request
from contextlib import redirect_stderr, redirect_stdout

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cli import EXIT_ALERT, EXIT_ERROR, EXIT_OK, main as cli_main, make_server  # noqa: E402
from fleet import (benjamini_hochberg, build_fleet_report, changepoint_break,  # noqa: E402
                   cusum_bias)
from generator import generate_fleet  # noqa: E402
from statsutil import chi2_sf  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = []


def check(name, passed, detail=""):
    RESULTS.append({"name": name, "passed": bool(passed), "detail": detail})
    print(f"  [{'PASS' if passed else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""))
    return passed


def _run_cli(argv):
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        return cli_main(argv)


def main():
    print("== golden evals: forecast-model-fleet-reliability-kit ==")
    fleet = generate_fleet()
    report = build_fleet_report(fleet)
    detail = {d["model_id"]: d for d in report["models_detail"]}
    planted = report["planted"]

    md5 = hashlib.md5(json.dumps(fleet, sort_keys=True).encode()).hexdigest()
    check("E1 generator determinism (fleet md5 pinned)",
          md5 == "34d217b48462cf6b9234d97b06cd9bed", f"md5={md5}")

    m07 = detail["M07"]
    check("E2 planted bias creep (M07) detected as bias by CUSUM",
          planted["M07"]["primary_reason"] == "bias"
          and planted["M07"]["tests_alerted"] == ["bias"]
          and m07["bias"]["statistic"] == 6.648309
          and m07["bias"]["p_value"] == 5.92957e-11,
          f"cusum={m07['bias']['statistic']} p={m07['bias']['p_value']}")

    m15 = detail["M15"]
    check("E3 planted level shift (M15) detected as break at the planted split",
          planted["M15"]["primary_reason"] == "break"
          and m15["break"]["statistic"] == 8.446918
          and m15["break"]["split_week"] == 32
          and m15["break"]["p_value"] == 1.16646e-15,
          f"z={m15['break']['statistic']} split={m15['break']['split_week']}")

    m19 = detail["M19"]
    check("E4 negative control (M19 noisy, unbiased): variance only, NOT bias",
          planted["M19"]["tests_alerted"] == ["variance"]
          and planted["M19"]["primary_reason"] == "variance"
          and m19["variance"]["statistic"] == 5.581848
          and m19["variance"]["p_value"] == 6.80366e-08
          and m19["bias"]["p_value"] == 0.318677,
          f"ratio={m19['variance']['statistic']} bias_p={m19['bias']['p_value']}")

    check("E5 BH headline: expected-by-chance vs actual alerts",
          report["total_tests"] == 72
          and report["expected_false_alerts_uncorrected"] == 3.6
          and report["expected_false_alerts_per_family"] == 1.2
          and report["bh_alert_count"] == 4
          and report["bh_alerted_models"] == ["M07", "M15", "M19"]
          and report["false_alert_models"] == [],
          f"alerts={report['bh_alert_count']} models={report['bh_alerted_models']}")

    clean = [d for d in report["models_detail"] if d["planted"] is None]
    check("E6 all 21 clean models healthy (no false alarm)",
          len(clean) == 21
          and all(d["tests_alerted"] == [] and d["tier"] == 4 for d in clean),
          "21/21 clean models unalerted")

    triage = report["triage"]
    check("E7 triage order + tiers pinned (break > bias > variance)",
          [t["model_id"] for t in triage] == ["M15", "M07", "M19"]
          and [t["primary_reason"] for t in triage] == ["break", "bias", "variance"]
          and [t["tier"] for t in triage] == [1, 2, 3],
          "M15 act-now, M07 degraded, M19 watch")

    codes = (_run_cli(["report"]), _run_cli(["check"]),
             _run_cli(["check", "--input", "/nonexistent-fleet.json"]))
    server = make_server(0)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health") as r:
            health_ok = json.loads(r.read())["status"] == "ok"
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/report",
            data=json.dumps({}).encode(), method="POST",
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req) as r:
            served = json.loads(r.read())
        serve_ok = served["bh_alert_count"] == 4
    finally:
        server.shutdown()
        server.server_close()
    check("E8 CLI exit codes 0/1/2 + serve round-trip",
          codes == (EXIT_OK, EXIT_ALERT, EXIT_ERROR) and health_ok and serve_ok,
          f"codes={codes} serve_ok={serve_ok}")

    hand_cusum = cusum_bias([1.0, 1.0, 1.0, 1.0], 1.0)
    hand_break = changepoint_break([0.0] * 20 + [3.0] * 20, 1.0)
    hand_bh = benjamini_hochberg(
        [("a", 0.001), ("b", 0.01), ("c", 0.04), ("d", 0.5)], q=0.05)
    check("E9 detectors match hand-computed cases (CUSUM / break / chi2 / BH)",
          hand_cusum["statistic"] == 2.0
          and hand_break["statistic"] == 9.486833
          and hand_break["split_week"] == 20
          and abs(chi2_sf(4.0, 2) - 0.1353352832366127) < 1e-12
          and hand_bh == {"a", "b"},
          f"cusum={hand_cusum['statistic']} break_z={hand_break['statistic']}")

    again = build_fleet_report(generate_fleet())
    check("E10 fleet report determinism (byte-identical dumps)",
          json.dumps(report, sort_keys=True) == json.dumps(again, sort_keys=True),
          "two independent builds identical")

    passed = sum(1 for r in RESULTS if r["passed"])
    out_report = {"kit": "forecast-model-fleet-reliability-kit",
                  "passed": passed, "total": len(RESULTS), "results": RESULTS}
    out = os.path.join(HERE, "eval_report.json")
    with open(out, "w") as f:
        json.dump(out_report, f, indent=2, sort_keys=True)
        f.write("\n")
    print(f"evals: {passed}/{len(RESULTS)} passed -> {out}")
    return 0 if passed == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
