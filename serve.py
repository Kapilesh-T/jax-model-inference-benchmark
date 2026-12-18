"""Source-tree compatibility wrapper."""
from jax_model_inference_benchmark.serve import Handler, main, predict

__all__ = ["Handler", "main", "predict"]

if __name__ == "__main__":
    main()
