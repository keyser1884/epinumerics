"""Serves web/dist for testing, with the same headers as the real host: python web/serve.py [port]"""
import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

dist = Path(__file__).parent / "dist"
headers = [line.strip().split(": ", 1) for line in (dist / "_headers").read_text().splitlines()[1:]]


class Handler(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript", ".mjs": "text/javascript", ".wasm": "application/wasm"}

    def end_headers(self):
        for name, value in headers:
            self.send_header(name, value)
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()


ThreadingHTTPServer.request_queue_size = 128  # the default of 5 drops connections when several browsers open at once
ThreadingHTTPServer(("", int(sys.argv[1]) if len(sys.argv) > 1 else 4178), partial(Handler, directory=dist)).serve_forever()
