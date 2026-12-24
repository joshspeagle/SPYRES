# SPDX-License-Identifier: GPL-3.0-or-later
"""A stand-in for ``samply record`` in the profile tests (``#2215``).

``fake_samply.py record --save-only --rate R -o OUT -- CMD...`` runs CMD
and then writes the synthetic profile of ``synthetic.py`` to OUT, exiting
with CMD's status. ``fake_samply.py record --save-only --rate R -o OUT
--pid PID`` records its arguments, waits for ``SIGINT`` and then writes the
profile, as ``samply`` does when attached. ``fake_samply.py load
--no-open PROFILE`` serves the ``/symbolicate/v5`` API for the synthetic
symbols and prints the two lines ``samply load`` prints.
"""

from __future__ import annotations

import http.server
import importlib.util
import json
import pathlib
import signal
import subprocess
import sys
import time

_HERE = pathlib.Path(__file__).resolve().parent


def _synthetic():  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location(
        "lab_profile_synthetic", _HERE / "synthetic.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _serve() -> int:
    table = _synthetic().symbols()
    token = "tok3n"

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            assert self.path == f"/{token}/symbolicate/v5", self.path
            body = json.loads(
                self.rfile.read(int(self.headers["Content-Length"]))
            )
            ((name, bid),) = body["memoryMap"]
            chains = table.get(f"{name}/{bid}", {})
            out = []
            for i, (_, addr) in enumerate(body["stacks"][0]):
                entry = {"frame": i, "module_offset": hex(addr), "module": name}
                chain = chains.get(f"{addr:#x}")
                if chain:
                    fn, fl, ln = chain[-1]
                    entry.update({"function": fn, "file": fl, "line": ln})
                    entry["inlines"] = [
                        {"function": f, "file": g, "line": n}
                        for f, g, n in chain[:-1]
                    ]
                out.append(entry)
            data = json.dumps({"results": [{"stacks": [out]}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args: object) -> None:
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    print(f"Local server listening at http://127.0.0.1:{port}", flush=True)
    print(
        "https://profiler.firefox.com/from-url/http%3A%2F%2F127.0.0.1%3A"
        f"{port}%2F{token}%2Fprofile.json/",
        flush=True,
    )
    server.serve_forever()
    return 0


def main(argv: list[str]) -> int:
    if argv[:1] == ["load"]:
        return _serve()
    assert argv[:2] == ["record", "--save-only"], argv
    out = pathlib.Path(argv[argv.index("-o") + 1])
    if "--" in argv:
        rc = subprocess.call(argv[argv.index("--") + 1 :])
        _synthetic().write(out)
        return rc
    stop = []
    signal.signal(signal.SIGINT, lambda *_: stop.append(1))
    (out.parent / "fake_samply_args.json").write_text(json.dumps(argv))
    while not stop:
        time.sleep(0.02)
    _synthetic().write(out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
