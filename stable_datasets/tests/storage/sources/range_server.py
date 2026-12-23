"""A local HTTP server that answers ``Range`` requests (``http.server`` does not), and records them."""

from __future__ import annotations

import http.server
import threading
from contextlib import contextmanager


class _Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _blob(self):
        data = self.server.files.get(self.path.lstrip("/"))
        if data is None:
            self.send_error(404)
        return data

    def do_HEAD(self):
        data = self._blob()
        if data is not None:
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()

    def do_GET(self):
        data = self._blob()
        if data is None:
            return
        header = self.headers.get("Range")
        with self.server.lock:
            self.server.requests.append(header)
            fail = self.server.fail_next > 0
            self.server.fail_next -= fail
        if fail:
            self.send_error(503)
            return
        if header is None or not self.server.honor_ranges:
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        lo, _, hi = header.removeprefix("bytes=").partition("-")
        lo = int(lo)
        hi = min(int(hi), len(data) - 1) if hi else len(data) - 1
        if lo >= len(data):
            self.send_error(416)
            return
        body = data[lo : hi + 1]
        self.send_response(206)
        self.send_header("Content-Range", f"bytes {lo}-{hi}/{len(data)}")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@contextmanager
def range_server(files: dict[str, bytes], *, honor_ranges: bool = True):
    """Serve ``{name: bytes}`` on 127.0.0.1; yields the server (``.url``, ``.requests``: every GET's Range header,
    ``.fail_next``: how many GETs to answer with 503 first)."""
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    server.files, server.requests, server.lock = files, [], threading.Lock()
    server.fail_next, server.honor_ranges = 0, honor_ranges
    server.url = f"http://127.0.0.1:{server.server_address[1]}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
