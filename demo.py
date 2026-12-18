"""End-to-end demo: fleet report, planted cases, and a serve round-trip."""
from __future__ import annotations

import json
import os
import sys
import threading
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fleet import build_fleet_report  # noqa: E402
from generator import generate_fleet  # noqa: E402


def _serve_roundtrip():
    from cli import make_server
    server = make_server(0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health") as r:
            health = json.loads(r.read())
        assert health["status"] == "ok", health
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/report",
            data=json.dumps({}).encode(), method="POST",
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req) as r:
            payload = json.loads(r.read())
        assert payload["models"] == 24, payload["models"]
        assert payload["bh_alerted_models"] == ["M07", "M15", "M19"], payload
        print(f"[serve] round-trip on 127.0.0.1:{port}: /health ok, "
              f"POST /report -> {payload['bh_alert_count']} BH alerts")
    finally:
        server.shutdown()
        server.server_close()


def run():
    print("== forecast-model-fleet-reliability-kit demo ==")
    report = build_fleet_report(generate_fleet())
    print(f"fleet: {report['models']} models, {report['total_tests']} tests, "
          f"BH q={report['bh_q']}")
    print(f"expected false alerts without correction: "
          f"{report['expected_false_alerts_uncorrected']} "
          f"({report['expected_false_alerts_per_family']} per test family)")
    print(f"BH alerts: {report['bh_alert_count']} across "
          f"{len(report['bh_alerted_models'])} models; "
          f"false alerts: {len(report['false_alert_models'])}")
    for entry in report["triage"]:
        print(f"  triage #{entry['rank']}: {entry['model_id']} "
              f"({entry['segment']}) tier {entry['tier']} {entry['tier_label']} "
              f"-- primary reason: {entry['primary_reason']} "
              f"(alerted: {', '.join(entry['tests_alerted'])})")
    planted = report["planted"]
    assert planted["M07"]["primary_reason"] == "bias", planted["M07"]
    assert planted["M15"]["primary_reason"] == "break", planted["M15"]
    assert planted["M19"]["primary_reason"] == "variance", planted["M19"]
    assert "bias" not in planted["M19"]["tests_alerted"], planted["M19"]
    assert report["false_alert_models"] == [], report["false_alert_models"]
    _serve_roundtrip()
    print("demo OK: creep->bias, shift->break, noisy->variance (not bias), "
          "no false alerts, serve round-trip passed")
    return 0


if __name__ == "__main__":
    sys.exit(run())
