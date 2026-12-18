"""CLI: generate / report / check / demo / serve.

check exit codes: 0 = no BH alert anywhere in the fleet,
1 = at least one BH alert (a model needs attention),
2 = data/IO error (e.g. a named --input file does not exist).
Other commands: 0 = success, 2 = error.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fleet import build_fleet_report  # noqa: E402
from generator import generate_fleet  # noqa: E402

EXIT_OK = 0
EXIT_ALERT = 1
EXIT_ERROR = 2


def _dump(obj):
    print(json.dumps(obj, indent=2, sort_keys=True))


def _load_fleet(path):
    if path is None:
        return generate_fleet()
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _report_for(args):
    return build_fleet_report(_load_fleet(getattr(args, "input", None)))


class _Handler(BaseHTTPRequestHandler):
    def _send_json(self, code, payload):
        body = (json.dumps(payload, sort_keys=True) + "\n").encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        if self.path == "/health":
            return self._send_json(200, {"status": "ok"})
        if self.path == "/report":
            return self._send_json(200, build_fleet_report(generate_fleet()))
        return self._send_json(404, {"error": "unknown endpoint"})

    def do_POST(self):  # noqa: N802
        if self.path != "/report":
            return self._send_json(404, {"error": "unknown endpoint"})
        length = int(self.headers.get("Content-Length", 0) or 0)
        try:
            raw = self.rfile.read(length) if length else b""
            body = json.loads(raw) if raw.strip() else {}
            if not isinstance(body, dict):
                raise ValueError("body must be a JSON object")
            fleet = body.get("fleet") or generate_fleet()
            return self._send_json(200, build_fleet_report(fleet))
        except (ValueError, TypeError, KeyError) as exc:
            return self._send_json(400, {"error": f"bad request: {exc}"})

    def log_message(self, *args):
        pass


def make_server(port):
    return HTTPServer(("127.0.0.1", port), _Handler)


def main(argv=None):
    p = argparse.ArgumentParser(prog="cli.py")
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--out", default=None)
    for name in ("report", "check"):
        sp = sub.add_parser(name)
        sp.add_argument("--input", default=None)
    sub.add_parser("demo")
    s = sub.add_parser("serve")
    s.add_argument("--port", type=int, default=8765)
    args = p.parse_args(argv)

    try:
        if args.cmd == "generate":
            fleet = generate_fleet()
            if args.out:
                with open(args.out, "w", encoding="utf-8") as fh:
                    json.dump(fleet, fh, indent=2, sort_keys=True)
                    fh.write("\n")
                print(f"wrote fleet ({len(fleet['models'])} models) -> {args.out}")
            else:
                _dump({m["model_id"]: {
                    "segment": m["segment"],
                    "planted": m["planted"],
                    "baseline_weeks": len(m["baseline"]),
                    "monitor_weeks": len(m["monitor"]),
                } for m in fleet["models"]})
            return EXIT_OK
        if args.cmd == "demo":
            import demo as demo_mod
            return demo_mod.run()
        if args.cmd == "serve":
            server = make_server(args.port)
            print(f"serving on http://127.0.0.1:{args.port} "
                  f"(GET /health, GET|POST /report)")
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            return EXIT_OK
        # report / check
        if args.input and not os.path.exists(args.input):
            print(f"error: input not found: {args.input}", file=sys.stderr)
            return EXIT_ERROR
        report = _report_for(args)
        if args.cmd == "report":
            _dump(report)
            return EXIT_OK
        _dump({"bh_alert_count": report["bh_alert_count"],
               "bh_alerted_models": report["bh_alerted_models"],
               "false_alert_models": report["false_alert_models"]})
        return EXIT_ALERT if report["bh_alert_count"] else EXIT_OK
    except (OSError, ValueError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
