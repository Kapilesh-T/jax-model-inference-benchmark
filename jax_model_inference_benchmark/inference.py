"""Backend-independent dense layer."""
from typing import TypeVar

import jax
import numpy as np
from numpy.typing import NDArray

ArrayT = TypeVar("ArrayT", NDArray[np.float32], jax.Array)


def inference(x: ArrayT, w: ArrayT, b: ArrayT) -> ArrayT:
    # Both supported backends preserve their array type for this expression.
    return x @ w + b
