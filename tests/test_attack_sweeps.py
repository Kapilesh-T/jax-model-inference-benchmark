import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_model_inference_benchmark.model import initialize, logits
from scripts.eval_attack_sweeps import random_noise, worst_restart


def test_random_noise_respects_budget_and_input_range():
    x = jnp.full((4, 64), 0.5)
    noisy = random_noise(x, 0.1, jax.random.PRNGKey(7))
    assert float(jnp.max(jnp.abs(noisy - x))) <= 0.1 + 1e-6
    assert float(jnp.min(noisy)) >= 0.0
    assert float(jnp.max(noisy)) <= 1.0


def test_random_noise_rejects_invalid_epsilon():
    with pytest.raises(ValueError, match="epsilon"):
        random_noise(jnp.zeros((1, 64)), 1.1, jax.random.PRNGKey(0))


def test_worst_restart_selects_highest_loss_candidate():
    weights = initialize(3)
    x = jnp.full((3, 64), 0.4)
    labels = jnp.array([0, 1, 2])
    candidates = [
        jnp.clip(x + 0.01, 0.0, 1.0),
        jnp.clip(x - 0.03, 0.0, 1.0),
        jnp.clip(x + 0.05, 0.0, 1.0),
    ]
    selected = worst_restart(weights, x, labels, candidates)
    rows = jnp.arange(x.shape[0])
    losses = [
        -jax.nn.log_softmax(logits(weights, candidate))[rows, labels]
        for candidate in candidates
    ]
    expected = jnp.max(jnp.stack(losses), axis=0)
    actual = -jax.nn.log_softmax(logits(weights, selected))[rows, labels]
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)


def test_worst_restart_requires_candidate():
    with pytest.raises(ValueError, match="candidate"):
        worst_restart(initialize(1), jnp.zeros((1, 64)), jnp.array([0]), [])
