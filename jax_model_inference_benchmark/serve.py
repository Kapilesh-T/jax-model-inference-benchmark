"""Local-only synthetic inference HTTP demonstration."""
import json
import logging
import socket
import threading
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from collections.abc import Callable
from typing import cast
from numpy.typing import NDArray

import jax
import numpy as np

from .inference import inference

logger = logging.getLogger(__name__)

WIDTH = 8
MAX_BODY = 4096
MAX_WORKERS = 4
REQUEST_TIMEOUT = 5.0


@lru_cache(maxsize=1)
def model() -> tuple[Callable[..., jax.Array], jax.Array, jax.Array]:
    weights = jax.device_put(np.ones((WIDTH, 2), dtype=np.float32))
    bias = jax.device_put(np.zeros(2, dtype=np.float32))
    return jax.jit(inference), weights, bias


def validate_values(values: object) -> NDArray[np.float32]:
    if not isinstance(values, list) or len(values) != WIDTH:
        raise ValueError("Expected eight numeric values")
    if any(type(v) not in (int, float) or abs(v) > 10000 for v in values):
        raise ValueError("Invalid numeric value")
    x = np.asarray(values, dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite input")
    return x


def predict(values: object) -> list[float]:
    x = validate_values(values)
    compiled, weights, bias = model()
    return cast(list[float], np.asarray(compiled(jax.device_put(x), weights, bias)).tolist())


class BoundedHTTPServer(ThreadingHTTPServer):
    """Reject excess connections instead of spawning unlimited threads."""

    def __init__(self, address: tuple[str, int], handler: type[BaseHTTPRequestHandler], max_workers: int = MAX_WORKERS) -> None:
        self.slots = threading.BoundedSemaphore(max_workers)
        super().__init__(address, handler)

    def process_request(self, request: socket.socket | tuple[bytes, socket.socket], client_address: tuple[str, int]) -> None:
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, request: socket.socket | tuple[bytes, socket.socket], client_address: tuple[str, int]) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()


class Handler(BaseHTTPRequestHandler):
    request_timeout = REQUEST_TIMEOUT

    def handle(self) -> None:
        # A timer shuts down socket I/O even if bytes keep arriving before
        # the inactivity timeout. It cannot interrupt native JAX compute.
        timer = threading.Timer(self.request_timeout, self.expire_connection)
        timer.daemon = True
        timer.start()
        try:
            super().handle()
        except OSError:
            pass  # peer disconnected or connection deadline expired
        finally:
            timer.cancel()
            timer.join()

    def expire_connection(self) -> None:
        try:
            self.request.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass  # socket already closed

    def setup(self) -> None:
        self.request.settimeout(self.request_timeout)
        super().setup()

    def predict_values(self, values: object) -> list[float]:
        return predict(values)

    def do_POST(self) -> None:
        port = cast(ThreadingHTTPServer, self.server).server_port
        local_hosts = {"localhost", "127.0.0.1", f"localhost:{port}", f"127.0.0.1:{port}"}
        hosts = self.headers.get_all("Host", [])
        if len(hosts) != 1 or hosts[0].strip().lower() not in local_hosts:
            self.send_error(400, "Expected local Host")
            return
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
            result = self.predict_values(payload)
        except (ValueError, TypeError, OverflowError, TimeoutError, RecursionError):
            self.send_error(400)
            return
        except OSError:
            raise  # connection failure is handled by handle()
        except Exception:
            logger.exception("Unexpected request processing failure")
            self.send_error(500)
            return
        body = json.dumps({"prediction": result}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main() -> None:
    # Warm the small model before accepting concurrent requests.
    predict([0] * WIDTH)
    with BoundedHTTPServer(("127.0.0.1", 8000), Handler) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
