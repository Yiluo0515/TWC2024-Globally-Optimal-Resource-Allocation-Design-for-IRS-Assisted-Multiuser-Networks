import csv
import time

import numpy as np

from .reproduce import H, beam, noise, norm2

now = time.perf_counter
g = 10.0


def sample(n, s):
    rng = np.random.default_rng([2026, n, s])

    def rice(x):
        return (
            x + (rng.normal(size=x.shape) + 1j * rng.normal(size=x.shape)) / np.sqrt(2)
        ) / np.sqrt(2)

    F = np.sqrt(0.001 * 25**-2.2) * rice(np.ones((n, 6)))
    U = np.sqrt(0.001 * 10**-2.8) * rice(
        np.exp(
            -1j
            * np.pi
            * np.outer(np.sin(np.linspace(-np.pi / 2, np.pi / 2, 4)), np.arange(n))
        )
    )
    V = 1.0 - 2 * ((np.arange(2 ** (n - 1))[:, None] >> np.arange(n - 1, -1, -1)) & 1)
    return (U * V[:, None, :]) @ F / np.sqrt(noise)


def update(C, p):
    # inverse diagonal of I + C diag(p), using two 2x2 Schur complements
    M = np.eye(4) + C * p[:, None, :]

    def inv(X):
        a, b = X[:, 0, 0], X[:, 0, 1]
        c, d = X[:, 1, 0], X[:, 1, 1]
        return (
            np.stack([d, -b, -c, a], 1).reshape(-1, 2, 2)
            / (a * d - b * c)[:, None, None]
        )

    A, B, D, E = M[:, :2, :2], M[:, :2, 2:], M[:, 2:, :2], M[:, 2:, 2:]

    def diag(X):
        return inv(X).diagonal(axis1=1, axis2=2).real

    d = np.column_stack([diag(A - B @ inv(E) @ D), diag(E - D @ inv(A) @ B)])
    return g * p * d / (1 - d)


def solve(C, p):
    for t in range(300):
        q = update(C, p)
        if np.max(abs(q / p - 1)) < 1e-9:
            return q.sum(1)
        p = q
    raise ValueError


def evaluate(A, n, s):
    t = now()
    C = A @ H(A)
    p = g / C.diagonal(axis1=1, axis2=2).real
    init = now() - t
    t = now()
    ref = solve(C, p)
    base = now() - t + init
    best = ref.argmin()
    ids = np.unique([0, best, len(C) // 2, len(C) - 1])
    np.testing.assert_allclose(ref[ids], norm2(beam(A[ids], g)), rtol=1e-7)
    rows = []
    for rounds in [0, 1, 2, 4, 8]:
        t = now()
        idx = np.arange(len(A))
        q = p
        # feasible ZF power at the best MRT configuration
        j = p.sum(1).argmin()
        ub = g * np.trace(np.linalg.inv(C[j])).real
        work = 0
        for k in range(rounds + 1):
            lower = q.sum(1)
            assert np.all(lower <= ref[idx] * (1 + 1e-7))
            keep = lower <= ub * (1 + 1e-8)
            idx = idx[keep]
            q = q[keep]
            if k < rounds:
                work += len(idx)
                q = update(C[idx], q)
        # query best lower bound, then batch all remaining non-pruned candidates
        l = q.sum(1)
        i = l.argmin()
        ub = solve(C[idx[i : i + 1]], q[i : i + 1])[0]
        mask = l <= ub * (1 + 1e-8)
        mask[i] = False
        rest = idx[mask]
        if len(rest):
            ub = min(ub, solve(C[rest], q[mask]).min())
        elapsed = now() - t + init
        np.testing.assert_allclose(ub, ref.min(), rtol=1e-7)
        rows.append(
            [
                n,
                s,
                rounds,
                len(C),
                1 + len(rest),
                sum(l <= ub * (1 + 1e-8)),
                work,
                base,
                elapsed,
                ref.min(),
                best,
            ]
        )
    return rows


if __name__ == "__main__":
    with open("ideal.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "N",
                "sample",
                "updates",
                "total",
                "solves",
                "sorted_solves",
                "partial_updates",
                "full_s",
                "screen_s",
                "opt_W",
                "index",
            ]
        )
        for n, count in [(8, 100), (16, 100)]:
            for s in range(count):
                rows = evaluate(sample(n, s), n, s)
                w.writerows(rows)
                f.flush()
                if s == 0:
                    print(rows, flush=True)
