# Generalized Benders decomposition

For an IRS sign vector $v$, write $A=\sum_n v_n D_n$ and $C=AA^H$. Noise is normalized to unit variance. The user SINR constraints define a common convex feasible set for the received matrix $Z=AW$ after rotating each desired signal onto the positive real axis.

## Optimality cut

At a full-row-rank configuration $i$, solve for the minimum-power beamformer $W_i$, set $P_i=\|W_i\|_F^2$ and solve $C_iY_i=A_iW_i$. Minimum norm implies $W_i=A_i^H Y_i$. First-order optimality of the minimum received-matrix cost gives $\mathrm{Re}\,\mathrm{tr}(Y_i^H Z)\ge P_i$ for every feasible $Z$. Expanding $\|W-A^H Y_i\|_F^2\ge0$ yields the master cut

$$
\eta \ge 2P_i-\mathrm{tr}(Y_i^H C Y_i).
$$

Equality holds at the generating configuration. The solver assumes full row rank and does not implement infeasibility cuts for rank-deficient channels.

## Master solver

Sixteen starting vectors receive three coordinate sweeps on channel energy. Two interference updates rank the distinct candidates. No known solution enters initialization.

Branch-and-bound is internal to the master. Replacing $C$ in each cut by a [node upper bound](report32.md) yields a valid subtree lower bound. Take the maximum with the [interference bound](ideal_notes.md). The default policy uses two updates per node and recomputes a five-update bound for surviving leaves. The first master search retains complete candidates that can still improve the incumbent. Later iterations update their cached bounds with each new cut. Pruned branches remain excluded because the incumbent cannot increase and added cuts cannot weaken a bound.

The default limits are 10 outer rounds and 100,000 master nodes. A complete level must fit the remaining budget. A gap of at most 1e-6 closes the search. Reported lower bounds may be conservatively clipped to the stopping threshold. The certificates use double precision. In the CSV, cut_prunes counts nodes crossing the pruning threshold directly after a cut, excluding nodes already removed by screening.
