"""Bounded white-box robustness probes for this repository's toy classifier."""
import jax
import jax.numpy as jnp

from .model import Weights, loss


def _project(candidate: jax.Array, clean: jax.Array, epsilon: float) -> jax.Array:
    return jnp.clip(jnp.clip(candidate, clean - epsilon, clean + epsilon), 0.0, 1.0)


def fgsm(weights: Weights, x: jax.Array, labels: jax.Array, epsilon: float) -> jax.Array:
    if not 0 <= epsilon <= 1:
        raise ValueError("epsilon must be in [0, 1]")
    gradient = jax.grad(loss, argnums=1)(weights, x, labels)
    return _project(x + epsilon * jnp.sign(gradient), x, epsilon)


@jax.jit
def _pgd_step(weights: Weights, candidate: jax.Array, x: jax.Array,
              labels: jax.Array, epsilon: float, step: float) -> jax.Array:
    gradient = jax.grad(loss, argnums=1)(weights, candidate, labels)
    return _project(candidate + step * jnp.sign(gradient), x, epsilon)


def pgd(weights: Weights, x: jax.Array, labels: jax.Array, epsilon: float,
        key: jax.Array, steps: int = 10) -> jax.Array:
    if not 0 <= epsilon <= 1 or not 1 <= steps <= 100:
        raise ValueError("epsilon or steps out of range")
    delta = jax.random.uniform(key, x.shape, minval=-epsilon, maxval=epsilon)
    candidate = _project(x + delta, x, epsilon)
    for _ in range(steps):
        candidate = _pgd_step(weights, candidate, x, labels, epsilon, epsilon / 4)
    return candidate
