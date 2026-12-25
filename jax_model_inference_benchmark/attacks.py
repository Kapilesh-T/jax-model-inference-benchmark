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


def _select_higher_loss(weights: Weights, candidate: jax.Array,
                        labels: jax.Array, best_candidate: jax.Array,
                        best_losses: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Keep the highest-loss candidate independently for every example."""
    candidate_losses = _per_example_loss(weights, candidate, labels)
    improved = candidate_losses > best_losses
    return (jnp.where(improved[:, None], candidate, best_candidate),
            jnp.maximum(best_losses, candidate_losses))


def pgd(weights: Weights, x: jax.Array, labels: jax.Array, epsilon: float,
        key: jax.Array, steps: int = 10, restarts: int = 1) -> jax.Array:
    """Run PGD and retain the highest-loss candidate per example.

    The clean input, every random start, and every post-update iterate are
    candidates. The supplied key is always the first restart; additional
    restarts are deterministically derived from it, preserving paired starts.
    """
    if (not 0 <= epsilon <= 1 or type(steps) is not int or not 1 <= steps <= 100
            or type(restarts) is not int or not 1 <= restarts <= 20):
        raise ValueError("epsilon, steps, or restarts out of range")

    # Include the unperturbed input as a valid candidate. This guarantees that
    # the selected attack cannot have higher accuracy merely because every
    # sampled adversarial candidate happened to increase the loss less.
    best_candidate = x
    best_losses = _per_example_loss(weights, x, labels)

    keys = ((key,) if restarts == 1
            else (key,) + tuple(jax.random.split(key, restarts - 1)))
    for restart_key in keys:
        delta = jax.random.uniform(restart_key, x.shape, minval=-epsilon, maxval=epsilon)
        candidate = _project(x + delta, x, epsilon)
        best_candidate, best_losses = _select_higher_loss(
            weights, candidate, labels, best_candidate, best_losses
        )
        for _ in range(steps):
            candidate = _pgd_step(weights, candidate, x, labels, epsilon, epsilon / 4)
            best_candidate, best_losses = _select_higher_loss(
                weights, candidate, labels, best_candidate, best_losses
            )
    return best_candidate
