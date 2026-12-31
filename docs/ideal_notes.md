# Interference-aware lower bounds

Run `python run.py finite` and `python run.py screen`. Each size uses 100 channels with seed [2026, N, sample] and the [model assumptions](model.md). Both suites enumerate phase representatives.

For user row aₖ and SINR target γ in linear units, the interference-free starting power is γ/‖aₖ‖². Cauchy–Schwarz and nonnegative interference make its sum a lower bound. Simultaneous maximum-ratio transmission need not be feasible.

The dual update is

$$
T_k(p)=\frac{\gamma}{a_k(I+\sum_{j\ne k}p_j a_j^H a_j)^{-1}a_k^H}.
$$

The uplink dual maximizes the sum of powers subject to 0 ≤ p ≤ T(p). Since T preserves order, iterating from T(0) maintains dual feasibility. With d = diag((I + C diag(p))⁻¹), the implementation computes γ p d/(1−d) elementwise.

In gbd_test.csv, rounds denotes preliminary updates, with −1 disabling screening. Queries count full beamforming evaluations requested by GBD. The 8-element experiment uses cached beamformers. The 16-element experiment evaluates selected configurations on demand. Both check against exhaustive powers.

In ideal.csv, solves counts complete batch evaluations after screening. sorted_solves is a retrospective count based on the known optimum. Timings include Gram matrices and power calculations but exclude channel generation and final beam recovery.
