import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_model_inference_benchmark.artifact import (
    MAX_BYTES, MAX_UNCOMPRESSED_BYTES, load_weights, save_weights,
)
from jax_model_inference_benchmark.attacks import fgsm, pgd
from jax_model_inference_benchmark.model import (
    accuracy, initialize, logits as jax_model_logits, loss, train,
)
from scripts.train_baseline import dataset, run


def test_seeded_training_and_integrity(tmp_path):
    x, _, y, _ = dataset(42)
    a = train(x[:64], y[:64], 42, 3)
    b = train(x[:64], y[:64], 42, 3)
    for one, two in zip(a, b, strict=True):
        np.testing.assert_array_equal(one, two)
    path = tmp_path / "weights.npz"
    digest = save_weights(path, a)
    assert path.with_suffix(".sha256").read_text().strip() == digest
    for one, two in zip(a, load_weights(path, digest), strict=True):
        np.testing.assert_array_equal(one, two)
    path.write_bytes(path.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="integrity"):
        load_weights(path, digest)
    with pytest.raises(ValueError, match="digest"):
        load_weights(path, "wrong")
    np.savez(path, w1=np.zeros((1,)))
    with pytest.raises(ValueError, match="members"):
        load_weights(path, hashlib.sha256(path.read_bytes()).hexdigest())
    np.savez(path, **{name: np.zeros((1,)) for name in a._fields})
    with pytest.raises(ValueError, match="array"):
        load_weights(path, hashlib.sha256(path.read_bytes()).hexdigest())


def test_real_training_smoke():
    metrics, weights, x, labels = run(42, 4)
    assert 0 <= metrics["clean_accuracy"] <= 1
    assert metrics["train_n"] + metrics["test_n"] == 1797
    assert accuracy(weights, x, labels) == metrics["clean_accuracy"]


@pytest.mark.parametrize("epsilon", [0., .05, .2])
def test_perturbation_scope(epsilon):
    weights = initialize(3)
    x = jnp.full((3, 64), .4)
    labels = jnp.array([0, 1, 2])
    for result in (fgsm(weights, x, labels, epsilon),
                   pgd(weights, x, labels, epsilon, jax.random.PRNGKey(3))):
        assert np.max(np.abs(result - x)) <= epsilon + 1e-6
        assert np.min(result) >= 0 and np.max(result) <= 1
        if epsilon == 0:
            np.testing.assert_array_equal(result, x)


def _per_example_loss(weights, values, labels):
    return -jax.nn.log_softmax(
        jax_model_logits(weights, values)
    )[jnp.arange(values.shape[0]), labels]


def test_pgd_restarts_select_highest_loss_per_example_and_include_baseline():
    weights = initialize(7)
    x = jnp.full((4, 64), .4)
    labels = jnp.array([0, 1, 2, 3])
    key = jax.random.PRNGKey(19)
    restart_keys = (key,) + tuple(jax.random.split(key, 2))
    candidates = [pgd(weights, x, labels, .2, restart_key, steps=4)
                  for restart_key in restart_keys]
    expected = np.max(np.stack([np.asarray(_per_example_loss(weights, item, labels))
                                for item in candidates]), axis=0)
    single = pgd(weights, x, labels, .2, key, steps=4)
    combined = pgd(weights, x, labels, .2, key, steps=4, restarts=3)
    np.testing.assert_allclose(
        _per_example_loss(weights, combined, labels), expected, atol=1e-6
    )
    np.testing.assert_array_equal(
        combined, pgd(weights, x, labels, .2, key, steps=4, restarts=3)
    )
    assert np.all(np.asarray(_per_example_loss(weights, combined, labels))
                  >= np.asarray(_per_example_loss(weights, single, labels)) - 1e-6)
    assert np.max(np.abs(combined - x)) <= .2 + 1e-6
    assert np.min(combined) >= 0 and np.max(combined) <= 1


def test_pgd_selected_loss_never_falls_below_clean_input():
    weights = initialize(11)
    x = jnp.full((4, 64), .4)
    labels = jnp.array([0, 1, 2, 3])
    result = pgd(weights, x, labels, .2, jax.random.PRNGKey(31), steps=4, restarts=3)
    assert np.all(np.asarray(_per_example_loss(weights, result, labels))
                  >= np.asarray(_per_example_loss(weights, x, labels)) - 1e-6)


def test_pgd_tracks_random_start_and_every_intermediate_iterate(monkeypatch):
    import jax_model_inference_benchmark.attacks as attacks

    weights = initialize(13)
    x = jnp.full((2, 64), .5)
    labels = jnp.array([0, 1])
    evaluated = [x]
    outputs = []

    def controlled_step(_weights, candidate, _x, _labels, _epsilon, _step):
        evaluated.append(candidate)
        index = len(outputs)
        values = jnp.array([0.0, 1.0]) if index == 0 else jnp.array([.5, .5])
        result = candidate.at[:, 0].set(values)
        outputs.append(result)
        evaluated.append(result)
        return result

    monkeypatch.setattr(attacks, "_pgd_step", controlled_step)
    selected = pgd(weights, x, labels, .5, jax.random.PRNGKey(17), steps=2)
    selected_losses = np.asarray(_per_example_loss(weights, selected, labels))
    for candidate in evaluated:
        candidate_losses = np.asarray(_per_example_loss(weights, candidate, labels))
        assert np.all(selected_losses >= candidate_losses - 1e-6)
    assert len(outputs) == 2


def test_gradient_finite_difference():
    weights = initialize(3)
    x = jnp.full((1, 64), .4)
    labels = jnp.array([2])
    gradient = jax.grad(loss, argnums=1)(weights, x, labels)
    delta = jnp.zeros_like(x).at[0, 4].set(.001)
    approx = (loss(weights, x + delta, labels) - loss(weights, x - delta, labels)) / .002
    np.testing.assert_allclose(gradient[0, 4], approx, atol=1e-4)


def test_validation():
    weights = initialize(3)
    x = jnp.zeros((1, 64))
    y = jnp.zeros(1, dtype=jnp.int32)
    with pytest.raises(ValueError):
        fgsm(weights, x, y, -1)
    with pytest.raises(ValueError):
        pgd(weights, x, y, .1, jax.random.PRNGKey(0), 0)
    with pytest.raises(ValueError):
        pgd(weights, x, y, .1, jax.random.PRNGKey(0), restarts=0)
    with pytest.raises(ValueError):
        pgd(weights, x, y, .1, jax.random.PRNGKey(0), restarts=21)
    with pytest.raises(ValueError):
        train(x, y, 0, 0)
    with pytest.raises(ValueError):
        save_weights(Path("bad"), weights)


def test_artifact_rejects_size_dtype_and_nonfinite(tmp_path):
    path = tmp_path / "weights.npz"
    path.write_bytes(b"x" * (MAX_BYTES + 1))
    with pytest.raises(ValueError, match="integrity"):
        load_weights(path, hashlib.sha256(path.read_bytes()).hexdigest())
    weights = initialize(3)
    arrays = {name: np.asarray(value) for name, value in zip(weights._fields, weights, strict=True)}
    for invalid in (arrays["w1"].astype(np.float64), np.full((64, 32), np.nan, dtype=np.float32)):
        np.savez(path, **(arrays | {"w1": invalid}))
        with pytest.raises(ValueError, match="array"):
            load_weights(path, hashlib.sha256(path.read_bytes()).hexdigest())


def test_artifact_rejects_oversized_uncompressed_member(tmp_path):
    path = tmp_path / "oversized.npz"
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        for name in ("w1.npy", "b1.npy", "w2.npy", "b2.npy"):
            payload = (b"x" * (MAX_UNCOMPRESSED_BYTES + 1)
                       if name == "w1.npy" else b"x")
            archive.writestr(name, payload)
    raw = path.read_bytes()
    assert len(raw) < MAX_BYTES
    with pytest.raises(ValueError, match="uncompressed size"):
        load_weights(path, hashlib.sha256(raw).hexdigest())
