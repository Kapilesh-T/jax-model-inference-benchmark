# Predeclared follow-up: independent split and initialization streams

**Status:** Protocol and implementation added; the 20-replicate experiment has not yet been executed or independently reproduced.

## Question

Does paired five-restart PGD change held-out accuracy relative to one-start PGD when dataset splitting, model initialization and attack randomness are controlled by separate deterministic random streams?

## Design

- 20 replicate pairs by default.
- Dataset: scikit-learn `load_digits`; stratified 80/20 train/test split.
- Model: repository 64→32→10 tanh MLP, 160 full-batch training steps.
- Attack: untargeted white-box L-infinity PGD, 10 steps, step size epsilon/4.
- Epsilon values: 0.10, 0.15 and 0.20.
- Paired comparison: PGD-1 versus PGD-5 on the same trained model, test split, epsilon and attack PRNG key. The first start is therefore shared.
- Independent sources: a NumPy `SeedSequence` with master seed 20261225 spawns three child streams; one generates split seeds, one initialization seeds and one attack seeds. The streams and every per-replicate seed are written to the output JSON.
- Primary outcome: paired difference in held-out accuracy, in percentage points, defined as PGD-1 accuracy minus PGD-5 accuracy.
- Summaries: mean and sample standard deviation of paired differences, plus the count of replicates with positive differences. Raw per-replicate results are retained.

## Why this design

The previous five-seed study reused one integer for both split and initialization, confounding those sources of variability. This follow-up uses independently spawned streams and records each seed. It does not make the data points fully independent across the paired PGD conditions: those are intentionally paired within each replicate. The 20 replicate pairs are independent draws from the three deterministic child streams.

## Reproduction

Install the repository's hash-locked dependencies, then run:

```bash
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m scripts.eval_independent_streams \
  --replicates 20 --master-seed 20261225 \
  --output results/research/independent-streams-20-replicates.json
```

A quick code-path test is included in the test suite. The full run may take substantially longer than the original five-seed experiment. Do not replace the predeclared seed, epsilon grid, model, or primary metric after inspecting results; deviations must be recorded as exploratory.

## Interpretation constraints

This is still one small dataset and one educational MLP. Twenty replicate pairs improve characterization of seed variability but do not establish broad generalization, worst-case robustness, or statistical significance across model families. PGD cross-entropy maximization is not identical to maximizing 0/1 error. The experiment is not AutoAttack, certified robustness, or a defense evaluation. Stronger claims require an independent implementation and reproduction by someone other than the author.
