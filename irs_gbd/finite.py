import csv

import numpy as np

from .ideal import g, sample, solve, update
from .reproduce import H, beam, norm2


def benchmark(n, s):
    A = sample(n, s)
    C = A @ H(A)
    ref = solve(C, g / C.diagonal(axis1=1, axis2=2).real)
    if n == 8:
        W = beam(A, g)
    for r in [-1, 0, 1, 2] if n == 8 else [1, 2]:
        p = g / C.diagonal(axis1=1, axis2=2).real
        for _ in range(r):
            p = update(C, p)
        lower = p.sum(1) if r >= 0 else np.zeros(len(C))
        assert np.all(lower <= ref * (1 + 1e-7))
        ub = np.inf
        for it in range(1, len(C) + 1):
            i = lower.argmin()
            w = W[i] if n == 8 else beam(A[i], g)
            P = float(norm2(w))
            Y = np.linalg.solve(C[i], A[i] @ w)
            cut = 2 * P - np.einsum("ijk,kj->i", C, Y @ H(Y)).real
            assert np.all(cut <= ref + 1e-7 * P)
            np.testing.assert_allclose(cut[i], P, rtol=1e-7)
            ub = min(ub, P)
            lower = np.maximum(lower, cut)
            if lower.min() >= ub * (1 - 1e-7):
                break
        np.testing.assert_allclose(ub, ref.min(), rtol=1e-6)
        yield [n, s, r, it, ub, lower.min()]


if __name__ == "__main__":
    with open("gbd_test.csv", "w") as f:
        writer = csv.writer(f)
        writer.writerow(["N", "sample", "rounds", "queries", "UB", "LB"])
        for n in [8, 16]:
            for s in range(100):
                writer.writerows(benchmark(n, s))
                f.flush()
