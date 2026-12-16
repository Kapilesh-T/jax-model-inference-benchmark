import jax
import jax.numpy as jnp
import numpy as np
import pytest

from benchmark import benchmark
from inference import inference


@pytest.mark.parametrize("shape", [(1, 2, 1), (4, 8, 3), (2, 1, 4)])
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
    for row in result["results"]:
        assert len(row["samples_ms"]) == 3
        assert row["median_ms"] > 0
        assert row["p95_ms"] >= row["median_ms"]
