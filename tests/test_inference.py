import jax
import jax.numpy as jnp
import numpy as np

from benchmark import inference


def test_dense_inference():
    x = jnp.array([[1., 2.]])
    w = jnp.array([[3.], [4.]])
    b = jnp.array([1.])
    np.testing.assert_allclose(jax.jit(inference)(x, w, b), [[12.]])
