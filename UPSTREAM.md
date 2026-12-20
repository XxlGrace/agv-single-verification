# Upstream source and provenance

- Upstream repository: <https://github.com/2047789253/DRS-DQN>
- Upstream commit pinned for this round: `cb07284a5989e0aca40668a485a1ded41098844d` (branch `main`, commit date 2026-12-16)
- Authors of upstream code: Baoqi Sun, Keming Wang (see upstream README/LICENSE)
- License: upstream `LICENSE` is retained in `UPSTREAM_LICENSE`; new research content licensing is left to the repository owner.

## Files copied verbatim into `my_experiments/`

| File | Upstream path | SHA-256 (matches upstream commit and local server `experiments/` & `my_experiments/`) | Differences |
|---|---|---|---|
| `env.py` | `experiments/env.py` | `f3b0eee79bc5ce74878dffe44280eb8ec833da99d3c96721e873d450fb1d56f5` | none |
| `layouts.py` | `experiments/layouts.py` | `3b07cebe20ca6adb3e18750a016300e5dff13998d14359abbdc50a1ff456849b` | none |
| `agent.py` | `experiments/agent.py` | `6373a1c950c601f41fbc56e33df00151a86466c12083ac8f31ee252b2a99508f` | none |
| `search_planners.py` | `experiments/search_planners.py` | `d462f52436c6be7f00852f50c0df957dc0d0387ed95166a1c86541e26d5d19fe` | none |
| `run_bottleneck_suite.py` | `experiments/run_bottleneck_suite.py` | `f403bd5f53d86d61c5aec029b05d67ddb927ead2699ae4af36136c299d2a1093` | none |
| `generate_apin_extras.py` | `experiments/generate_apin_extras.py` | (reference only; used to mirror `classify_failure_episodes`) | none |
| `test_dstar_potential.py` | `experiments/test_dstar_potential.py` | (7 upstream verification tests) | none |

The local server training directory was `~/Work/xxl/DRS-DQN/my_experiments` (copied from
`experiments/*.py` for Experiment 5). SHA-256 values of these five core files were identical in
both locations before and after all experiments (see `results/exp06/baseline_manifest.json`).

## How to obtain the author's original JSON results

At the pinned commit, the author's three main-result files are:

- `experiments/results_bottleneck/BN240k_Layout-2_drs_dqn_decoupled_s2023.json`
- `experiments/results_bottleneck/BN240k_Layout-2_drs_dqn_decoupled_s2024.json`
- `experiments/results_bottleneck/BN240k_Layout-2_drs_dqn_decoupled_s2025.json`

Raw URLs: `https://raw.githubusercontent.com/2047789253/DRS-DQN/cb07284a5989e0aca40668a485a1ded41098844d/experiments/results_bottleneck/<filename>`

These author files are **not** local training outputs; they are read only for descriptive
author-vs-local comparison. Local runs are stored under the server directory `$RUNS`.

## New code added in this repository

`run_one.py`, `register_existing.py`, `reeval_saved.py`, `summarize_reproduction.py`,
`trace_core.py`, `evaluate_traces.py`, `analyze_failures.py`, `replay_trace.py` are new and do
not alter upstream reward, action, transition, update, obstacle, or termination logic.
