# Predeclared follow-up: independent split and initialization streams

**Status:** The predeclared 20-replicate experiment completed in GitHub Actions run [51815142005](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/runs/51815142005). External independent reproduction remains pending.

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

The previous five-seed study reused one integer for both split and initialization, confounding those sources of variability. This follow-up uses independently spawned streams and records each seed. It does not make the data points fully independent across the paired PGD conditions: those are intentionally paired within each replicate. The three seed streams are independently spawned and deterministic. However, all repetitions reuse the same finite `load_digits` dataset; their stratified splits overlap and are not 20 independent draws of new datasets. The design separates seed sources, not dataset populations.


## Results from the predeclared 20-replicate run

The run completed on the CPU backend with Python 3.12.16, JAX 0.12.1, NumPy 2.5.5 and scikit-learn 1.10.0. It used master seed 20261225, 20 repetitions, 160 training steps, 10 PGD steps and epsilon values 0.10, 0.15 and 0.20. The mean clean accuracy was 93.85% (sample SD 1.15 percentage points).

| Epsilon | PGD-1 mean accuracy | PGD-5 mean accuracy | Mean paired difference | Sample SD of paired differences | PGD-5 lower accuracy |
|---:|---:|---:|---:|---:|---:|
| 0.10 | 60.60% | 60.08% | 0.51 pp | 0.43 pp | 17/20 |
| 0.15 | 28.14% | 26.19% | 1.94 pp | 0.92 pp | 20/20 |
| 0.20 | 5.15% | 3.49% | 1.67 pp | 0.56 pp | 20/20 |

At epsilon 0.10, two repetitions tied and one had a negative paired difference; at epsilon 0.15 and 0.20 all 20 paired differences were positive. These are descriptive summaries, not a significance test or a population-level confidence statement.

- GitHub Actions run: [51815142005](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/runs/51815142005).
- Commit evaluated: `a3c57f74d5a5ff502e5ba5324bcd1db48a9c65f1`.
- Artifact ZIP SHA-256: `216e49eb84a55b7fdf60c4fc3d07fa0af68f3b34b8e8327c0de4425b4e47de57`.
- Raw JSON SHA-256: `b768d7243e7d818e253e1bd57da936f89200abc8d366dd4dfcc4da4adf09caf9`.

The raw JSON contains all 20 split, initialization and attack seeds and per-repetition metrics. The artifact is retained by GitHub Actions; the run link above is the provenance record.

## Reproduction

Install the repository's hash-locked dependencies, then run:

```bash
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m scripts.eval_independent_streams \
  --replicates 20 --master-seed 20261225 \
  --output results/research/independent-streams-20-replicates.json
```

A quick code-path test is included in the test suite. The full run may take substantially longer than the original five-seed experiment. The CI reproduction script runs it in the `--ci` mode and stores the JSON in the `cpu-benchmark` workflow artifact. Do not replace the predeclared seed, epsilon grid, model, or primary metric after inspecting results; deviations must be recorded as exploratory.

## Interpretation constraints

This is still one small dataset and one educational MLP. Twenty repetitions improve characterization of variability induced by the split, initialization and attack seed streams. Because they reuse one finite dataset and overlapping stratified splits, they do not constitute 20 independent datasets or establish broad generalization. They also do not establish worst-case robustness or statistical significance across model families. PGD cross-entropy maximization is not identical to maximizing 0/1 error. The experiment is not AutoAttack, certified robustness, or a defense evaluation. Stronger claims require an independent implementation and reproduction by someone other than the author.
