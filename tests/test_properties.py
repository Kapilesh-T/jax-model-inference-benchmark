"""Deterministic in-process fuzzing of the actual HTTP validation path."""
import io
import json
from http.client import parse_headers
from types import SimpleNamespace

from hypothesis import given, settings, strategies as st

from jax_model_inference_benchmark.serve import Handler


class MemoryHandler(Handler):
    """Exercise do_POST without opening 10,000 sockets."""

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
json_values = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats() | st.text(max_size=30),
    lambda children: st.lists(children, max_size=12) |
    st.dictionaries(st.text(max_size=8), children, max_size=5),
    max_leaves=20,
)
bodies = st.one_of(st.binary(max_size=4200), json_values.map(
    lambda value: json.dumps(value).encode("ascii")),
    st.lists(st.integers(-10000, 10000), min_size=8, max_size=8).map(
        lambda value: json.dumps(value).encode("ascii")),
)


@settings(max_examples=5000, derandomize=True, database=None, deadline=None)
@given(body=bodies)
def test_body_fuzz(body):
    headers = (f"Host: localhost\r\nContent-Type: application/json\r\n"
               f"Content-Length: {len(body)}\r\n").encode()
    dispatch(body, headers)


@settings(max_examples=5000, derandomize=True, database=None, deadline=None)
@given(
    host=st.one_of(st.sampled_from(["localhost", "127.0.0.1:8000"]),
                   st.text(alphabet="abcdefghijklmnopqrstuvwxyz:./0123456789 ", max_size=50)),
    length=st.one_of(st.just(str(len(valid))), st.text(alphabet="1234567890 +-", max_size=100)),
    content=st.sampled_from(["application/json", "application/json; charset=utf-8", "text/plain"]),
    extra=st.sampled_from(["", "Host: localhost\r\n", "Content-Length: 2\r\n",
                           "Transfer-Encoding: chunked\r\n"]),
)
def test_header_fuzz(host, length, content, extra):
    headers = (f"Host: {host}\r\nContent-Length: {length}\r\n"
               f"Content-Type: {content}\r\n{extra}").encode()
    dispatch(valid, headers)
