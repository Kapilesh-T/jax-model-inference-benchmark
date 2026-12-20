"""Deterministic in-process fuzzing of the actual HTTP validation path."""
import io
import json
from http.client import parse_headers
from types import SimpleNamespace

from hypothesis import given, settings, strategies as st

from jax_model_inference_benchmark.serve import Handler, validate_values


class MemoryHandler(Handler):
    """Exercise do_POST without opening 10,000 sockets."""

    def predict_values(self, values):
        # Run the real validator; JAX execution is covered by socket integration tests.
        total = float(validate_values(values).sum())
        return [total, total]

    def send_error(self, code, message=None, explain=None):
        self.status = code

    def send_response(self, code, message=None):
        self.status = code

    def send_header(self, keyword, value):
        pass

    def end_headers(self):
        pass


def dispatch(body, headers):
    handler = object.__new__(MemoryHandler)
    handler.server = SimpleNamespace(server_port=8000)
    handler.headers = parse_headers(io.BytesIO(headers + b"\r\n"))
    handler.rfile = io.BytesIO(body)
    handler.wfile = io.BytesIO()
    handler.path = "/predict"
    handler.status = None
    handler.do_POST()
    assert handler.status in {200, 400, 413, 415}
    if handler.status == 200:
        result = json.loads(handler.wfile.getvalue())
        assert len(result["prediction"]) == 2
    return handler.status


valid = b"[1,1,1,1,1,1,1,1]"
@settings(max_examples=5000, derandomize=True, database=None, deadline=1000)
@given(payload=st.binary(min_size=8, max_size=128), variant=st.integers(0, 7))
def test_body_fuzz(payload, variant):
    numbers = [value - 128 for value in payload[:8]]
    choices = (
        payload,
        json.dumps(numbers).encode(),
        json.dumps({"value": payload.hex(), "nested": [numbers, None]}).encode(),
        json.dumps([True, *numbers[1:]]).encode(),
        json.dumps([float("nan"), *numbers[1:]]).encode(),
        json.dumps([10001 + payload[0], *numbers[1:]]).encode(),
        json.dumps(numbers[:-1]).encode(),
        payload * 520,
    )
    body = choices[variant]
    headers = (f"Host: localhost\r\nContent-Type: application/json\r\n"
               f"Content-Length: {len(body)}\r\n").encode()
    dispatch(body, headers)


@settings(max_examples=5000, derandomize=True, database=None, deadline=1000)
@given(payload=st.binary(min_size=8, max_size=128), variant=st.integers(0, 7))
def test_header_fuzz(payload, variant):
    noisy = payload.hex()
    host = "localhost" if variant != 0 else noisy
    length = str(len(valid)) if variant != 1 else noisy
    content = "application/json" if variant != 2 else "text/" + noisy
    extra = {3: "Host: localhost\r\n", 4: "Content-Length: 2\r\n",
             5: "Transfer-Encoding: chunked\r\n"}.get(variant, "")
    if variant == 6:
        length = str(int.from_bytes(payload, "big"))
    elif variant == 7:
        length = "+" + str(len(valid))
    headers = (f"Host: {host}\r\nContent-Length: {length}\r\n"
               f"Content-Type: {content}\r\n{extra}X-Fuzz: {noisy}\r\n").encode()
    dispatch(valid, headers)
