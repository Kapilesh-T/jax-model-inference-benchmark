import jax
import jax.numpy as jnp
import numpy as np
import pytest

import benchmark as benchmark_module
from benchmark import benchmark, prepare_device_args
from inference import inference


@pytest.mark.parametrize("shape", [(1, 2, 1), (4, 8, 3), (2, 1, 4), (128, 256, 128)])
def test_equivalence(shape):
    batch, width, outputs = shape
    rng = np.random.default_rng(42)
    args = tuple(rng.standard_normal(s).astype(np.float32)
                 for s in [(batch, width), (width, outputs), (outputs,)])
    expected = inference(*args)
    device_args = tuple(jnp.asarray(a) for a in args)
    for fn in (inference, jax.jit(inference)):
        np.testing.assert_allclose(fn(*device_args), expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("args", [(0, 2, 2, 1), (2, 2, 2, 0), (2049, 2, 2, 1)])
def test_invalid(args):
    with pytest.raises(ValueError):
        benchmark(*args)


def test_metrics():
    result = benchmark(2, 4, 2, 3)
    assert len(result["results"]) == 3
    assert result["repeats"] == 3
    assert result["backend_init_ms"] >= 0
    assert result["transfer_ms"] >= 0
    for row in result["results"]:
        assert len(row["samples_ms"]) == 3
        assert row["median_ms"] > 0
        assert row["p95_ms"] >= row["median_ms"]
        assert row["iqr_ms"] >= 0


def test_device_initialization_is_timed_separately(monkeypatch):
    events = []
    payload = (np.ones((2, 2), dtype=np.float32),)
    times = iter([0.0, 0.012, 0.013, 0.0133])

    def devices():
        events.append("devices")
        return ["mock-device"]

    def device_put(array):
        events.append(array.shape)
        return array

    monkeypatch.setattr(benchmark_module.jax, "devices", devices)
    monkeypatch.setattr(benchmark_module.jax, "device_put", device_put)
    monkeypatch.setattr(benchmark_module.time, "perf_counter", lambda: next(times))
    actual, names, init_ms, transfer_ms = prepare_device_args(payload)
    assert actual[0] is payload[0]
    assert names == ["mock-device"]
    assert events == ["devices", (1,), (2, 2)]
    assert init_ms == pytest.approx(12.0)
    assert transfer_ms == pytest.approx(0.3)
