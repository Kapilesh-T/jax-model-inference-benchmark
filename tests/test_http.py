import http.client
import json
import threading
from http.server import HTTPServer

import pytest

from serve import Handler


@pytest.fixture
def server():
    with HTTPServer(("127.0.0.1", 0), Handler) as httpd:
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
