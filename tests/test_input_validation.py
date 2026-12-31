import jax.numpy as jnp
import numpy as np
import pytest

from jax_model_inference_benchmark.model import train


def valid_batch():
    return jnp.zeros((2, 64), dtype=jnp.float32), jnp.array([0, 9], dtype=jnp.int32)


@pytest.mark.parametrize(
    "features,targets,message",
    [
        (jnp.zeros((64,), dtype=jnp.float32), jnp.array([0]), "2D batch"),
        (jnp.zeros((1, 63), dtype=jnp.float32), jnp.array([0]), "64 features"),
        (jnp.zeros((0, 64), dtype=jnp.float32), jnp.array([], dtype=jnp.int32), "non-empty"),
        (np.zeros((2, 64), dtype=np.float64), jnp.array([0, 1]), "float32"),
        (jnp.full((2, 64), jnp.nan, dtype=jnp.float32), jnp.array([0, 1]), "finite"),
        (jnp.full((2, 64), 1.1, dtype=jnp.float32), jnp.array([0, 1]), "finite"),
        (jnp.zeros((2, 64), dtype=jnp.float32), jnp.array([0]), "one label"),
        (jnp.zeros((2, 64), dtype=jnp.float32), jnp.array([0.0, 1.0]), "integer dtype"),
        (jnp.zeros((2, 64), dtype=jnp.float32), jnp.array([-1, 1]), "class indices"),
        (jnp.zeros((2, 64), dtype=jnp.float32), jnp.array([0, 10]), "class indices"),
    ],
)
def test_train_rejects_invalid_batches(features, targets, message):
    with pytest.raises(ValueError, match=message):
        train(features, targets, seed=1, epochs=1)


@pytest.mark.parametrize("epochs", [0, -1, 1.5, True, "2"])
def test_train_rejects_invalid_epoch_count(epochs):
    features, targets = valid_batch()
    with pytest.raises(ValueError, match="positive integer"):
        train(features, targets, seed=1, epochs=epochs)


def test_train_accepts_valid_float32_digit_batch():
    features, targets = valid_batch()
    weights = train(features, targets, seed=1, epochs=1)
    assert all(np.isfinite(np.asarray(parameter)).all() for parameter in weights)


@pytest.mark.parametrize("seed", [-1, 2**32, True, 1.5, "42"])
def test_train_rejects_invalid_seed(seed):
    features, targets = valid_batch()
    with pytest.raises(ValueError, match="seed must be an integer"):
        train(features, targets, seed=seed, epochs=1)
