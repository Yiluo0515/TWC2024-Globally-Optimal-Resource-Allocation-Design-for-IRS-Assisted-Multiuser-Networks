# 32-element channels and independent benchmark

Run `python run.py structured` and `python run.py stress`. The standalone tree search provides a cross-check for GBD. Both use the same node bound. The solver sees only the noise-normalized channel contributions.

## Known optimum

Seed 90210 plus the sample index assigns 32 elements to four shuffled groups of eight. Within group r, each contribution is a rank-one matrix with a common user vector and a common BS direction, multiplied by a hidden sign, a positive amplitude and a phase in [−0.58, 0.58] radians. The four BS directions are orthogonal. User vectors are either orthogonal or mixed.

The channel Gram matrix is a sum of four user-vector outer products weighted by squared coherent group gains. All within-group phase differences have positive cosine. Matching the hidden signs maximizes every weight simultaneously. Flipping an entire group preserves the optimum. For any fixed received matrix Z, the minimum power is tr(Zᴴ C⁻¹ Z), which decreases in the positive-semidefinite order as C increases. Minimizing over the same feasible Z proves optimality.

For perturbed cases add independent unit complex Gaussian noise scaled by ε to both hops before path loss. The same seeds pair perturbation levels. The original signs then have no optimality guarantee.

## Subtree bound

Let A₀ be the sum of assigned contributions and J the unassigned indices. For Hermitian E, |E| replaces eigenvalues by their absolute values, so ±E ⪯ |E|. Expanding the channel Gram matrix gives the upper bound

Cmax = A₀A₀ᴴ + Σ_{n∈J}(DₙDₙᴴ + |A₀Dₙᴴ + DₙA₀ᴴ|) + Σ_{n<m in J}|DₙDₘᴴ + DₘDₙᴴ|.

Global sign symmetry fixes the first sign in the search order. The bound can be loose when different cross terms require incompatible signs. The three 16-element stress cases agree with exhaustive search. All three 32-element stress cases exhaust the standalone search budget.
