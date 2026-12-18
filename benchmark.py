"""Source-tree CLI compatibility wrapper."""
from jax_model_inference_benchmark.benchmark import (
    benchmark,
    main,
    measure,
    prepare_device_args,
    synchronize,
)

__all__ = ["benchmark", "main", "measure", "prepare_device_args", "synchronize"]

if __name__ == "__main__":
    main()
