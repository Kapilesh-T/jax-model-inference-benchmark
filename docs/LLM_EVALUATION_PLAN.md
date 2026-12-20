# Planned local LLM evaluation (not yet executed)

Candidate: [NVIDIA garak](https://github.com/NVIDIA/garak), an open-source LLM vulnerability scanner (Apache-2.0 according to the upstream repository). Upstream source and license inspected 20 December 2026. Select a released version and a small locally available open-weight model with a verified license and checksum; do not treat a development-branch version as a validated dependency.

Use a separate environment, record scanner and model revisions, configuration, evaluation categories, operating system and CPU/memory constraints. Restrict evaluation to that authorized local model; keep networking and external targets disabled where feasible. Retain raw artifacts only after checking that they contain no secrets or personal data. Report probe counts and limitations, and explain each observed failure in your own words.

Status: no suitable local LLM and locked scanner environment were verified during this pass. No probes or results are claimed. This work is intentionally separate from the JAX project runtime and requires learner participation.
