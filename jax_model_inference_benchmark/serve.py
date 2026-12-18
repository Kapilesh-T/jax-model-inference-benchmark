"""Local-only synthetic inference HTTP demonstration."""
import json
from http.server import BaseHTTPRequestHandler, HTTPServer

import jax
import numpy as np

from .inference import inference

WIDTH = 8
MAX_BODY = 4096
WEIGHTS = jax.device_put(np.ones((WIDTH, 2), dtype=np.float32))
BIAS = jax.device_put(np.zeros(2, dtype=np.float32))
MODEL = jax.jit(inference)


def predict(values):
    if not isinstance(values, list) or len(values) != WIDTH:
        raise ValueError("Expected eight numeric values")
    if any(type(v) not in (int, float) or abs(v) > 10000 for v in values):
        raise ValueError("Invalid numeric value")
    x = np.asarray(values, dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite input")
    return np.asarray(MODEL(jax.device_put(x), WEIGHTS, BIAS)).tolist()


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        self.request.settimeout(5)
        super().setup()

    def do_POST(self):
        if self.path != "/predict":
            self.send_error(404)
            return
        if self.headers.get_content_type() != "application/json":
            self.send_error(415)
            return
        try:
            lengths = self.headers.get_all("Content-Length", [])
            if self.headers.get("Transfer-Encoding") is not None or len(lengths) != 1:
                self.send_error(400)
                return
            if not lengths[0].isascii() or not lengths[0].isdigit():
                self.send_error(400)
                return
            size = int(lengths[0])
            if not 0 < size <= MAX_BODY:
                self.send_error(413)
                return
            raw = self.rfile.read(size)
            if len(raw) != size:
                self.send_error(400)
                return
            payload = json.loads(raw)
            result = predict(payload)
        except (ValueError, TypeError, OverflowError, TimeoutError, RecursionError):
            self.send_error(400)
            return
        body = json.dumps({"prediction": result}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main():
    with HTTPServer(("127.0.0.1", 8000), Handler) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
