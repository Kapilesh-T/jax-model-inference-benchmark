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


def train(x: jax.Array, labels: jax.Array, seed: int, epochs: int = 160) -> Weights:
    if epochs < 1:
        raise ValueError("epochs must be positive")
    weights = initialize(seed)
    for _ in range(epochs):
        weights = train_step(weights, x, labels)
    return weights


def accuracy(weights: Weights, x: jax.Array, labels: jax.Array) -> float:
    return float(jnp.mean(jnp.argmax(logits(weights, x), axis=1) == labels))
