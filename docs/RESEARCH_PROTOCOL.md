# Research protocol and experiment log template

## Purpose

This document defines a cautious, repeatable way to extend the repository's existing educational benchmark and adversarial-robustness experiment. It is a protocol, not a claim that new experiments have been run or that the current project contains a novel attack or defense.

## 1. Separate the research questions

### A. Dense inference performance

Question: how do NumPy, eager JAX and compiled JAX behave for the same synthetic dense operation on a specified machine and software stack?

- Independent variables: batch size, input width, output width, backend and (only in a separately controlled study) hardware.
- Primary measurements: median latency, p95 latency, IQR, raw samples and rows per second.
- Secondary observations: initialization, placement and compilation intervals.
- Correctness: compare outputs with the float64 reference before interpreting timing.
- Controls: identical input arrays, dtype, workload shape, repeat count, precision setting and CPU availability where applicable.

Do not combine the synthetic benchmark with classifier training or attack evaluation. A faster matrix multiplication does not imply a more robust classifier.

### B. Classifier robustness

Question: how does the documented small digits classifier's held-out accuracy change under the specified untargeted FGSM and PGD perturbations?

- Dataset: the bundled scikit-learn 8×8 digits dataset.
- Model: the repository's documented 64→32→10 dense classifier.
- Split: stratified train/test split as implemented by the training script.
- Threat model: white-box, untargeted, L-infinity-bounded perturbations with input clipping to [0, 1].
- Attacks: the repository's FGSM and seeded random-start PGD implementations.
- Independent variables: attack method, epsilon and random seed.
- Primary measurement: held-out classification accuracy.
- Reproducibility: retain configuration, per-seed metrics and raw machine-readable reports.

The current PGD configuration uses one random start per seed. It is not a proof of worst-case robustness. Accuracy under these attacks is not a certified robustness measurement.

## 2. Hypotheses must be written before running

Example hypothesis format:

> For the specified model, data split procedure and evaluation implementation, increasing epsilon will reduce held-out accuracy on average.

This is a testable expectation, not a result. Record the hypothesis and analysis plan before executing a new experiment. Do not rewrite a hypothesis after seeing the output and present it as pre-registered.

## 3. Minimum experiment record

For every run, preserve:

- Run identifier and UTC timestamp.
- Git commit SHA and working-tree cleanliness.
- Python, JAX, NumPy and scikit-learn versions as applicable.
- Operating system, CPU/GPU model, driver and device identifier.
- Dataset source/version and split seed.
- Model architecture and training configuration.
- Attack name, epsilon, step count, step size, random-start policy and seed.
- Batch size and evaluation sample count.
- Raw per-seed/per-run metrics and the exact command used.
- Any failures, exclusions or deviations from the planned protocol.

Never replace raw results with only a chart or average. Keep generated reports out of source control unless they are intentionally reviewed, reproducible project evidence.

## 4. Analysis rules

- Report the number of seeds and evaluation examples.
- Report mean and standard deviation with the convention stated (the existing report uses population standard deviation).
- Show per-seed values where practical; aggregate metrics can hide instability.
- Compare epsilon-zero attack output with clean evaluation as an implementation sanity check.
- Check that perturbations remain within the declared L-infinity budget and valid input range.
- Do not compare results across different data splits, model versions or hardware as if only one variable changed.
- Do not infer causality from a single run.
- Include negative, inconclusive and failed results.
- State whether results are exploratory, replicated locally, or independently reproduced.

## 5. Proposed extension sequence

1. Reproduce the current baseline and robustness report without changing code.
2. Verify each result against the existing reference and inspect per-seed outputs.
3. Add one controlled change at a time (for example, a second PGD restart count or a different epsilon grid).
4. Add tests for the new configuration and perturbation constraints.
5. Run the same seeds and evaluation split for baseline and modified configuration.
6. Compare paired per-seed results and report limitations.
7. Only then decide whether a larger dataset, stronger model, additional attack or defense is justified.

Do not introduce adversarial training, a new dataset or a new model architecture merely to make the project look larger. Each extension should answer a clearly stated question and fit the available compute budget.

## 6. Experiment log template

Copy this section for each new experiment.

### Identification

- Run ID:
- Date/time (UTC):
- Git commit:
- Research question:
- Pre-run hypothesis:

### Environment

- OS/kernel:
- CPU:
- GPU and driver (or “not used”):
- Python:
- JAX:
- NumPy:
- Other dependencies:

### Configuration

- Dataset and version:
- Split seed(s):
- Model and training settings:
- Attack/configuration:
- Epsilon values:
- Steps/restarts:
- Exact command:

### Results

- Number of runs/seeds:
- Per-run raw metrics location:
- Aggregate metric and definition:
- Failed or excluded runs:
- Correctness/constraint checks:

### Interpretation

- What the evidence supports:
- What it does not support:
- Deviations and confounders:
- Reproduction status:
- Next experiment:

## 7. Publication and claim discipline

A repository experiment is not automatically a peer-reviewed research contribution. Before describing work as novel, compare it with relevant literature, identify a defensible research gap, design an appropriate baseline and obtain independent review. Cite datasets, methods and external code. Disclose AI assistance and do not describe AI-generated prose as independent scientific validation.

The current project is an educational engineering and research-learning platform. Its existing results are limited to the model, dataset, attacks, software versions and CPU conditions documented in [ROBUSTNESS](ROBUSTNESS.md) and [METHODOLOGY](METHODOLOGY.md).


## 8. Controlled sensitivity sweep implementation

The repository now includes `scripts/eval_attack_sweeps.py` for an exploratory extension of the protocol.

Run a short code-path smoke test:

```sh
python -m scripts.eval_attack_sweeps --smoke
```

Run the full configured grid and preserve the JSON output:

```sh
python -m scripts.eval_attack_sweeps --output results/attack-sweeps.json
```

The default grid evaluates random-noise draws, PGD step counts (5, 10 and 20) and PGD restart counts (1, 3 and 5) for epsilons 0.05, 0.10 and 0.20 across seeds 42–46. PGD uses a fixed step size of epsilon/4. The step-count sweep reuses a matched random initialization across step counts for each seed and epsilon to reduce initialization as a confounder. For restart evaluation, the script selects the highest per-example cross-entropy among the sampled random starts.

The smoke mode uses one seed, two epsilon values, one PGD step count, one restart and five training epochs. It checks execution paths only; its outputs must not be presented as research findings.

The JSON records environment versions, configuration, baseline metadata and per-seed measurements. Inspect the raw per-draw and per-configuration data before calculating aggregate summaries. This implementation is not a certified attack, and maximizing over a finite set of random starts does not establish the true worst-case perturbation. Random noise is a non-adversarial baseline.
