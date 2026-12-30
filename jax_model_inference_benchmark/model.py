"""Small educational two-layer classifier; no network or model downloads."""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np


class Weights(NamedTuple):
    w1: jax.Array
    b1: jax.Array
    w2: jax.Array
    b2: jax.Array


def initialize(seed: int) -> Weights:
    if type(seed) is not int or not 0 <= seed <= 0xFFFFFFFF:
        raise ValueError("seed must be an integer in [0, 2**32 - 1]")
    k1, k2 = jax.random.split(jax.random.PRNGKey(seed))
    return Weights(jax.random.normal(k1, (64, 32)) * np.float32(0.125),
                   jnp.zeros(32), jax.random.normal(k2, (32, 10)) * np.float32(0.18),
                   jnp.zeros(10))


def logits(weights: Weights, x: jax.Array) -> jax.Array:
    return jnp.tanh(x @ weights.w1 + weights.b1) @ weights.w2 + weights.b2


def loss(weights: Weights, x: jax.Array, labels: jax.Array) -> jax.Array:
    return -jnp.mean(jax.nn.log_softmax(logits(weights, x))[jnp.arange(x.shape[0]), labels])


@jax.jit
def train_step(weights: Weights, x: jax.Array, labels: jax.Array,
               rate: float = 0.2) -> Weights:
    gradients = jax.grad(loss)(weights, x, labels)
    return Weights(*(p - rate * g for p, g in zip(weights, gradients, strict=True)))


def _validate_training_data(x: jax.Array, labels: jax.Array) -> None:
    """Fail early with actionable errors before tracing the training step."""
    features = np.asarray(x)
    targets = np.asarray(labels)

    if features.ndim != 2 or features.shape[0] == 0 or features.shape[1] != 64:
        raise ValueError("x must be a non-empty 2D batch with 64 features per row")
    if features.dtype != np.float32:
        raise ValueError("x must use float32 features")
    if not np.isfinite(features).all() or np.any(features < 0) or np.any(features > 1):
        raise ValueError("x must contain only finite values in [0, 1]")
    if targets.ndim != 1 or targets.shape[0] != features.shape[0]:
        raise ValueError("labels must be a 1D array with one label per input row")
    if not np.issubdtype(targets.dtype, np.integer):
        raise ValueError("labels must use an integer dtype")
    if np.any(targets < 0) or np.any(targets > 9):
        raise ValueError("labels must be class indices in [0, 9]")


def train(x: jax.Array, labels: jax.Array, seed: int, epochs: int = 160) -> Weights:
    if type(epochs) is not int or epochs < 1:
        raise ValueError("epochs must be a positive integer")
    _validate_training_data(x, labels)
    weights = initialize(seed)
    for _ in range(epochs):
        weights = train_step(weights, x, labels)
    return weights


def accuracy(weights: Weights, x: jax.Array, labels: jax.Array) -> float:
    return float(jnp.mean(jnp.argmax(logits(weights, x), axis=1) == labels))
