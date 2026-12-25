"""Bounded white-box robustness probes for this repository's toy classifier."""
import jax
import jax.numpy as jnp

from .model import Weights, loss, logits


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


def _per_example_loss(weights: Weights, candidate: jax.Array,
                      labels: jax.Array) -> jax.Array:
    log_probabilities = jax.nn.log_softmax(logits(weights, candidate))
    return -log_probabilities[jnp.arange(candidate.shape[0]), labels]


def pgd(weights: Weights, x: jax.Array, labels: jax.Array, epsilon: float,
        key: jax.Array, steps: int = 10, restarts: int = 1) -> jax.Array:
    """Run PGD and, for multiple restarts, retain the highest-loss result per example.

    A single restart uses the original key directly to preserve the existing
    baseline experiment. Multiple restarts split the supplied key deterministically.
    """
    if (not 0 <= epsilon <= 1 or type(steps) is not int or not 1 <= steps <= 100
            or type(restarts) is not int or not 1 <= restarts <= 20):
        raise ValueError("epsilon, steps, or restarts out of range")
    keys = (key,) if restarts == 1 else tuple(jax.random.split(key, restarts))
    best_candidate: jax.Array | None = None
    best_losses: jax.Array | None = None
    for restart_key in keys:
        delta = jax.random.uniform(restart_key, x.shape, minval=-epsilon, maxval=epsilon)
        candidate = _project(x + delta, x, epsilon)
        for _ in range(steps):
            candidate = _pgd_step(weights, candidate, x, labels, epsilon, epsilon / 4)
        candidate_losses = _per_example_loss(weights, candidate, labels)
        if best_candidate is None or best_losses is None:
            best_candidate, best_losses = candidate, candidate_losses
        else:
            improved = candidate_losses > best_losses
            best_candidate = jnp.where(improved[:, None], candidate, best_candidate)
            best_losses = jnp.maximum(best_losses, candidate_losses)
    if best_candidate is None:
        raise RuntimeError("PGD requires at least one restart")
    return best_candidate
