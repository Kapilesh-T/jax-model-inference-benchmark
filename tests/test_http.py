import http.client
import json
import threading
import socket
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from serve import BoundedHTTPServer, Handler, predict


@pytest.fixture
def server():
    predict([0] * 8)
    with BoundedHTTPServer(("127.0.0.1", 0), Handler) as httpd:
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            yield httpd.server_port
        finally:
            httpd.shutdown()
            thread.join(timeout=5)


@pytest.mark.parametrize("path,body,content_type,status", [
    ("/predict", "[1,1,1,1,1,1,1,1]", "application/json", 200),
    ("/predict", "[]", "application/json", 400),
    ("/predict", "[NaN,0,0,0,0,0,0,0]", "application/json", 400),
    ("/predict", "[Infinity,0,0,0,0,0,0,0]", "application/json", 400),
    ("/predict", b"\xff", "application/json", 400),
    ("/predict", "{", "application/json", 400),
    ("/predict", "x" * 4097, "application/json", 413),
    ("/predict", "[]", "text/plain", 415),
    ("/missing", "[]", "application/json", 404),
])
def test_http(server, path, body, content_type, status):
    conn = http.client.HTTPConnection("127.0.0.1", server, timeout=10)
    try:
        conn.request("POST", path, body, {"Content-Type": content_type})
        response = conn.getresponse()
        data = response.read()
        assert response.status == status
        if status == 200:
            assert json.loads(data) == {"prediction": [8.0, 8.0]}
    finally:
        conn.close()


@pytest.mark.parametrize("headers", [
    [("Content-Length", "2"), ("Content-Length", "2")],
    [("Content-Length", "2"), ("Transfer-Encoding", "chunked")],
    [("Content-Length", "+2")],
    [],
])
def test_invalid_framing(server, headers):
    conn = http.client.HTTPConnection("127.0.0.1", server, timeout=10)
    try:
        conn.putrequest("POST", "/predict")
        conn.putheader("Content-Type", "application/json")
        for name, value in headers:
            conn.putheader(name, value)
        conn.endheaders(b"[]")
        response = conn.getresponse()
        assert response.status == 400
        response.read()
    finally:
        conn.close()


def test_deep_json(server):
    test_http(server, "/predict", "[" * 1500 + "]" * 1500, "application/json", 400)


def test_concurrent_clients(server):
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(test_http, server, "/predict",
                               "[1,1,1,1,1,1,1,1]", "application/json", 200)
                   for _ in range(3)]
        for future in futures:
            future.result(timeout=10)


def test_absolute_deadline_and_worker_limit():
    entered = threading.Event()

    class ShortDeadline(Handler):
        request_timeout = 0.6

        def handle(self):
            entered.set()
            super().handle()

    with BoundedHTTPServer(("127.0.0.1", 0), ShortDeadline, max_workers=1) as httpd:
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        address = ("127.0.0.1", httpd.server_port)
        try:
            with socket.create_connection(address, timeout=3) as slow:
                assert entered.wait(timeout=3)
                slow.sendall(b"POST /predict HTTP/1.0\r\n")
                with socket.create_connection(address, timeout=3) as excess:
                    try:
                        assert excess.recv(1) == b""
                    except ConnectionResetError:
                        pass
                # Keep the socket active without completing headers.
                start = time.monotonic()
                for _ in range(12):
                    try:
                        slow.sendall(b"x")
                    except OSError:
                        break
                    time.sleep(0.08)
                try:
                    assert slow.recv(1) == b""
                except ConnectionResetError:
                    pass
                assert time.monotonic() - start < 2.5
            # Wait until the worker releases its slot, then prove recovery.
            limit = time.monotonic() + 3
            while not httpd.slots.acquire(blocking=False):
                assert time.monotonic() < limit
                time.sleep(0.01)
            httpd.slots.release()
            test_http(httpd.server_port, "/predict", "[1,1,1,1,1,1,1,1]",
                      "application/json", 200)
        finally:
            httpd.shutdown()
            thread.join(timeout=5)


def test_truncated_body(server):
    with socket.create_connection(("127.0.0.1", server), timeout=3) as sock:
        sock.sendall(b"POST /predict HTTP/1.0\r\nContent-Type: application/json\r\n"
                     b"Content-Length: 10\r\n\r\n[]")
        sock.shutdown(socket.SHUT_WR)
        assert b" 400 " in sock.makefile("rb").readline()
