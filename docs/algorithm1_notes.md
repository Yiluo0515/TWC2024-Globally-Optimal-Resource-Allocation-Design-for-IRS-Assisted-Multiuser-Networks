# Diagnostic for Algorithm 1 in arXiv:2302.12664v1

Run `python run.py diagnostic`. This separate diagnostic starts at 0000 on the first 10 dB channel. One normalized unit equals 8.9472406e−5 W. Solver warnings and infeasible numerical outputs are retained for inspection. Do not treat raw.csv as a certified trajectory.

Taking the Schur complement of the identity in equation (16) gives diagonal blocks S−GGᴴ and T−WᴴW, with off-diagonal block X−GW. The first block is positive semidefinite with nonpositive trace and therefore zero. This forces X=GW. Strict feasibility fails. Large T can magnify a small numerical residual in the first block.

In the explicit Lagrangian of equation (17), an unbounded positive semidefinite T forces the corresponding diagonal dual block to vanish for a finite infimum. Its block row and column then vanish as well. Setting W=0, S=GGᴴ and choosing any SINR-feasible X bounds the dual value above by zero. Zero multipliers attain zero. This argument concerns the displayed v1 formulation without a trace cap.

bounded.csv tests a trace cap of 1.01 times the largest zero-forcing power across all configurations. repair.csv separately uses logic-based cuts and sign symmetry. It effectively evaluates eight representatives. Neither diagnostic supplies the main GBD results.
