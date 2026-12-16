"""Compare warm dense inference latency on synthetic inputs."""
import statistics
import time

import jax
import jax.numpy as jnp
import numpy as np


def inference(x, w, b):
    return x @ w + b


def measure(fn, args, repeats=20):
    def run():
        result = fn(*args)
        if hasattr(result, 'block_until_ready'):
            result.block_until_ready()
        return result

    run()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        run()
        samples.append((time.perf_counter() - start) * 1000)
    return statistics.median(samples)


def main():
    rng = np.random.default_rng(42)
    args = tuple(rng.standard_normal(shape).astype(np.float32)
                 for shape in [(128, 256), (256, 128), (128,)])
    device_args = tuple(jax.device_put(a) for a in args)
    for a in device_args:
        a.block_until_ready()
    compiled = jax.jit(inference)
    expected = inference(*args)
    np.testing.assert_allclose(np.asarray(compiled(*device_args)), expected,
                               rtol=1e-3, atol=1e-3)
    print(f'JAX {jax.__version__}; NumPy {np.__version__}; devices: {jax.devices()}')
    for name, fn, inputs in [('NumPy', inference, args),
                              ('JAX eager', inference, device_args),
                              ('JAX JIT', compiled, device_args)]:
        print(f'{name}: {measure(fn, inputs):.3f} ms median')


if __name__ == '__main__':
    main()
