import io
import json
import os
import sys
import threading
import unittest
import urllib.request
from contextlib import redirect_stderr, redirect_stdout

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cli import EXIT_ALERT, EXIT_ERROR, EXIT_OK, main as cli_main, make_server


def _run_cli(argv):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = cli_main(argv)
    return code, out.getvalue(), err.getvalue()


class TestCli(unittest.TestCase):
    def test_generate_summary(self):
        code, out, _ = _run_cli(["generate"])
        self.assertEqual(code, EXIT_OK)
        summary = json.loads(out)
        self.assertEqual(len(summary), 24)
        self.assertEqual(summary["M07"]["planted"], "bias_creep")
        self.assertEqual(summary["M01"]["baseline_weeks"], 52)
        self.assertEqual(summary["M01"]["monitor_weeks"], 64)

    def test_generate_out_roundtrip_through_report(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "fleet.json")
            code, _, _ = _run_cli(["generate", "--out", path])
            self.assertEqual(code, EXIT_OK)
            code, out, _ = _run_cli(["report", "--input", path])
            self.assertEqual(code, EXIT_OK)
            self.assertEqual(json.loads(out)["bh_alert_count"], 4)

    def test_report(self):
        code, out, _ = _run_cli(["report"])
        self.assertEqual(code, EXIT_OK)
        report = json.loads(out)
        self.assertEqual(report["bh_alerted_models"], ["M07", "M15", "M19"])

    def test_check_exit_alert(self):
        code, out, _ = _run_cli(["check"])
        self.assertEqual(code, EXIT_ALERT)
        self.assertEqual(json.loads(out)["bh_alert_count"], 4)

    def test_check_missing_input_is_error(self):
        code, _, err = _run_cli(["check", "--input", "/nonexistent-fleet.json"])
        self.assertEqual(code, EXIT_ERROR)
        self.assertIn("not found", err)

    def test_serve_roundtrip(self):
        server = make_server(0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health") as r:
                self.assertEqual(json.loads(r.read())["status"], "ok")
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/report") as r:
                payload = json.loads(r.read())
            self.assertEqual(payload["models"], 24)
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/report",
                data=json.dumps({}).encode(), method="POST",
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req) as r:
                payload = json.loads(r.read())
            self.assertEqual(payload["bh_alerted_models"], ["M07", "M15", "M19"])
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
