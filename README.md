# GBD for one-bit IRS phase optimization

**Generalized Benders decomposition (GBD)** minimizes base-station transmit power by jointly selecting discrete reflecting phases and continuous beamforming weights in a multiuser MISO downlink. Branch-and-bound serves only as the internal solver for the 32-element GBD master problem.

The reference system has six transmit antennas, four single-antenna users, no direct link, and a 10 dB SINR target per user. Each reflecting element selects either 0 or π.

This repository reproduces selected experiments from the work of **Yifei Wu et al.**, [*Globally Optimal Resource Allocation Design for IRS-Assisted Multiuser Networks with Discrete Phase Shifts*](https://arxiv.org/abs/2302.12664v1). The interference-aware bounds and the 32-element GBD experiments are extensions developed in this repository.

## Quick start

Use Python 3.11. From the repository root on macOS or Linux, run:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run.py gbd
```

The last command writes **303 runs** to `outputs/gbd.csv` and the bound history to `outputs/gbd_trace.csv`. Use `--out outputs/trial2` to keep an earlier run. The default output directory is separate from the [reference results](reference/). Keep Python assertions enabled for numerical checks.

## How GBD works

1. Initialize the IRS signs using channel energy and a low-cost interference estimate.
2. Fix the signs and solve the continuous beamforming subproblem. Its feasible power updates the upper bound.
3. Generate a Benders optimality cut from the dual solution. The cut is tight at the current configuration.
4. Solve the discrete master using the accumulated cuts and interference-aware lower bounds. The internal tree search prunes groups of configurations and caches surviving candidates.
5. Stop when the relative gap closes or a budget is exhausted. Otherwise, query the next configuration selected by the master.

See the [derivation and stopping rules](docs/gbd.md) and [implementation](irs_gbd/gbd.py).

## Solve one instance

```python
import numpy as np
from irs_gbd.gbd import gbd

with np.load("reference/case_mixed_0.1.npz") as data:
    F, U = data["F"], data["U"]
    D = U.T[:, :, None] * F[:, None, :] / np.sqrt(data["noise"])

signs, history, status, nodes, cut_prunes, seconds = gbd(D)
upper, lower = history[-1]
print(status, len(history), upper, 1 - lower / upper)
```

Here `F` has shape (N, 6) and `U` has shape (4, N) with conjugate user channels already stored as rows. The solver returns signs in input order. In CSV files, 0 encodes +1 and 1 encodes −1. Powers are in watts.

## Reference results

The same 100 structured and perturbed 32-element channels were used for each policy. One outer iteration equals one complete beamforming solve. Timings include initialization and the master search.

| Interference updates | Mean GBD rounds | Max rounds | Mean master nodes | Mean time |
|---|---:|---:|---:|---:|
| 2 per node | 1.18 | 3 | 154.9 | 7.21 ms |
| 5 per node | 1.10 | 2 | 148.5 | 8.47 ms |
| **Adaptive (default)** | **1.10** | **2** | **154.9** | **7.20 ms** |

The adaptive policy closed 90 cases in one round and 10 in two. All 100 matched the independent [benchmark](reference/cert32.csv). The 40 unperturbed cases have analytically known optimal signs. These iteration counts depend on channel structure, initialization and bound quality. Timings are machine-specific.

**Limits.** Three additional unstructured Rician cases reached the node budget during the first master solve. Their gaps were 91–97%. Only `closed` indicates a numerical certificate at the requested tolerance. Both `node_limit` and `round_limit` return a feasible incumbent with an unresolved gap.

[Per-instance results](reference/gbd.csv) · [Iteration history](reference/gbd_trace.csv) · [Channel construction](docs/report32.md)

## Reproduce the experiments

| Command | Purpose |
|---|---|
| `python run.py gbd` | Main 32-element GBD study and three stress cases |
| `python run.py finite` | [8- and 16-element GBD](docs/ideal_notes.md) with an enumerated master |
| `python run.py screen` | Measure the cost of interference-aware screening |
| `python run.py four` | [4-element model](docs/model.md), SOCP checks and [LP/MILP comparison](docs/comparison.md) |
| `python run.py structured` | Independent 32-element tree-search benchmark |
| `python run.py stress` | Benchmark on unstructured Rician channels |
| `python run.py diagnostic` | [Original paper's SDP diagnostic](docs/algorithm1_notes.md), which may issue solver warnings |
| `python run.py all` | Run all suites except the SDP diagnostic |

## Development

The [test suite](tests/test_solvers.py) checks beamforming against an independent SOCP, sign symmetry, lower-bound monotonicity, GBD, known solutions and budget handling. [GitHub Actions](.github/workflows/tests.yml) runs the tests and the main experiment on pushes and pull requests. When reporting results, include the revision, experiment command, channel family, solver budgets and termination status.
