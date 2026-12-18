"""Source-tree compatibility wrapper."""
from jax_model_inference_benchmark.serve import (
    BoundedHTTPServer,
    Handler,
    main,
    predict,
)

__all__ = ["BoundedHTTPServer", "Handler", "main", "predict"]

if __name__ == "__main__":
    main()
