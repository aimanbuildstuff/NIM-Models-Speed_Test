import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parent
ALLOWED_PATHS = {"/visualize.html", "/results.json"}


def allowed_result_path(target):
    path = urlsplit(target).path
    if path == "/":
        return "/visualize.html"
    if path in ALLOWED_PATHS:
        return path
    return None


class ResultsHandler(SimpleHTTPRequestHandler):
    def _serve_allowed_path(self, method):
        path = allowed_result_path(self.path)
        if path is None:
            self.send_error(404)
            return
        self.path = path
        method()

    def do_GET(self):
        self._serve_allowed_path(super().do_GET)

    def do_HEAD(self):
        self._serve_allowed_path(super().do_HEAD)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Serve only visualize.html and results.json on loopback"
    )
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args(argv)

    handler = partial(ResultsHandler, directory=ROOT)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    print(f"Serving benchmark results at http://127.0.0.1:{server.server_port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
