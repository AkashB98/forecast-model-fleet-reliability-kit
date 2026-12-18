"""No-network enforcement: with sockets blocked, the pipeline still works."""
import os
import socket
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class _Blocker:
    def __init__(self, *a, **k):
        raise RuntimeError("network access blocked in hermetic test")


class TestNoNetwork(unittest.TestCase):
    def setUp(self):
        self._real_socket = socket.socket
        socket.socket = _Blocker
        import urllib.request as urlreq
        self._real_urlopen = urlreq.urlopen
        urlreq.urlopen = lambda *a, **k: (_ for _ in ()).throw(
            RuntimeError("network access blocked in hermetic test"))

    def tearDown(self):
        socket.socket = self._real_socket
        import urllib.request as urlreq
        urlreq.urlopen = self._real_urlopen

    def test_full_pipeline_offline(self):
        from fleet import build_fleet_report
        from generator import generate_fleet
        report = build_fleet_report(generate_fleet())
        self.assertEqual(report["bh_alerted_models"], ["M07", "M15", "M19"])

    def test_no_module_opens_sockets_at_import(self):
        for mod in ("generator", "statsutil", "fleet", "cli", "demo"):
            sys.modules.pop(mod, None)
        import cli, demo, fleet, generator, statsutil  # noqa: F401
        self.assertTrue(True)


if __name__ == "__main__":
    unittest.main()
