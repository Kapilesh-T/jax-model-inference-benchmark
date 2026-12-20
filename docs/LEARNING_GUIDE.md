# Learning guide

1. Reimplement the dense layer with NumPy.
2. Explain shapes and broadcasting.
3. Compare eager JAX and JIT.
4. Explain asynchronous dispatch and synchronization.
5. Run three workload sizes and interpret results.
6. Reproduce on NVIDIA hardware when available.
7. Explain serving input validation and resource limits.

Record your own observations and commits. AI-assisted starter code is not evidence of independent mastery.

## Personal CPU timing exercise (20 December 2026)

[DEV article: JAX JIT first-call vs second-call timing](https://dev.to/kapilesh/jax-jit-on-a-cpu-my-first-call-vs-second-call-timing-experiment-4mmf) records the learner's Google Colab test on `cpu:0`. A 256 × 256 matrix of ones was multiplied by itself using the same JIT function twice, synchronizing each result. The first timed call took about 13.26 ms and the second 1.33 ms. The report is AI-generated from the learner's actual notebook evidence. This two-call exercise illustrates the need to distinguish first-call overhead from steady-state measurements, but does not isolate compilation, establish cache state, compare backends, or reproduce the full benchmark. Continue with repeated fresh-process runs and numerical correctness checks before drawing performance conclusions.

## Roadmap learning work (not completed by AI-assisted implementation)

Explain the train/test separation, logits, cross-entropy, gradient descent, the difference between a model's parameters and inputs, FGSM vs. PGD, and why epsilon zero must match clean accuracy. Rerun the experiment on your own machine and write your own observations. A mentor should assess a live walkthrough. Do not present AI-generated notes as independent authorship. Model extraction, training-data poisoning, LLM evaluation and adversarial training remain separate exercises.
