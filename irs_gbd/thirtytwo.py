"""32-element, 1-bit. Input D[n] = outer(U[:,n], F[n,:])/sigma."""

import csv
import time

import numpy as np

from .ideal import g, solve
from .reproduce import H, beam, noise, norm2


def rnd(r, shape):
    return (r.normal(size=shape) + 1j * r.normal(size=shape)) / np.sqrt(2)


def make(seed, kind, eps):
    r = np.random.default_rng(90210 + seed)
    Q = np.linalg.qr(rnd(r, (6, 6)))[0][:4]
    L = np.linalg.qr(rnd(r, (4, 4)))[0]
    if kind != "orthogonal":
        L = L @ (np.eye(4) + 0.25 * rnd(r, (4, 4)))
    j = r.permutation(np.repeat(np.arange(4), 8))
    signs = r.choice([-1, 1], 32)
    z = r.uniform(0.65, 1.35, 32) * signs * np.exp(1j * r.uniform(-0.58, 0.58, 32))
    F = Q[j] * np.sqrt(6) * z[:, None]
    U = L[:, j] * 2
    # Keep the same perturbation direction at every magnitude
    F += eps * rnd(r, F.shape)
    U += eps * rnd(r, U.shape)
    F *= np.sqrt(0.001 * 25**-2.2)
    U *= np.sqrt(0.001 * 10**-2.8)
    return U.T[:, :, None] * F[:, None, :] / np.sqrt(noise), signs, j, F, U


def gram(D, V):
    A = (V @ D.reshape(len(D), -1)).reshape(-1, 4, 6)
    return A @ H(A)


def val(C):
    return solve(C, g / C.diagonal(axis1=1, axis2=2).real)


def absolute(X):
    d, Q = np.linalg.eigh(X)
    return (Q * abs(d)[..., None, :]) @ H(Q)


def search(D, limit=100000, rtol=1e-6):
    n = len(D)
    t = time.perf_counter()
    E = D[:, None] @ H(D[None, :])
    E = E + H(E)
    E[np.arange(n), np.arange(n)] = 0
    T = E.trace(axis1=2, axis2=3).real
    # Grow an ordering by strongest aggregate coupling to assigned signs
    order = [np.argmax(abs(T).sum(1))]
    while len(order) < n:
        score = abs(T[order]).sum(0)
        score[order] = -1
        order.append(np.argmax(score))
    E = E[order][:, order]
    D = D[order]
    T = T[order][:, order]
    # blind starts and greedy trace maximization
    V = np.random.default_rng(83).choice([-1.0, 1.0], (16, n))
    V[0] = 1
    for _ in range(3):
        for i in range(n):
            V[:, i] = np.where(V @ T[i] >= 0, 1.0, -1.0)
    V = np.unique(V * V[:, :1], axis=0)
    P = val(gram(D, V))
    best = V[P.argmin()]
    ub = P.min()
    queries = len(P)
    for _ in range(10):
        V = best * (1 - 2 * np.eye(n))
        P = val(gram(D, V))
        queries += n
        if P.min() >= ub:
            break
        ub = P.min()
        best = V[P.argmin()]
    start = ub
    # remaining unassigned pairs: bound each signed Hermitian term by its spectral absolute value
    rem = absolute(E)
    V = np.ones((1, 1))
    nodes = 0
    low = 0.0
    last = 0
    for k in range(1, n + 1):
        if nodes + len(V) > limit:
            break
        nodes += len(V)
        last = k
        if k == n:
            P = val(gram(D, V))
            queries += len(P)
            if P.min() < ub:
                best = V[P.argmin()]
                ub = P.min()
            low = ub * (1 - rtol)
            break
        tail = (D[k:] @ H(D[k:])).sum(0) + rem[k:, k:].sum((0, 1)) / 2
        lbs = []
        for m in range(0, len(V), 512):
            B = V[m : m + 512]
            cross = (B @ E[:k, k:].reshape(k, -1)).reshape(len(B), n - k, 4, 4)
            cap = gram(D[:k], B) + tail + absolute(cross).sum(1)
            lbs.extend(val(cap) * (1 - 1e-9))
        lbs = np.array(lbs)
        low = min(ub * (1 - rtol), max(low, lbs.min()))
        V = V[lbs < ub * (1 - rtol)]
        if not len(V):
            break
        V = np.column_stack([V.repeat(2, 0), np.tile([1.0, -1.0], len(V))])
    v = best[np.argsort(order)]
    return v, ub, low, nodes, last, queries, start, time.perf_counter() - t


if __name__ == "__main__":
    with open("cert32.csv", "w") as file:
        w = csv.writer(file)
        w.writerow(
            [
                "kind",
                "eps",
                "seed",
                "power_W",
                "lower_W",
                "nodes",
                "depth",
                "queries",
                "initial_W",
                "seconds",
                "known_W",
                "signs",
            ]
        )
        for kind, e, count in [
            ("orthogonal", 0, 20),
            ("mixed", 0, 20),
            ("mixed", 0.01, 20),
            ("mixed", 0.05, 20),
            ("mixed", 0.1, 20),
        ]:
            for s in range(count):
                D, key, j, F, U = make(s, kind, e)
                v, p, l, n, d, q, start, t = search(D)
                A = np.einsum("n,nij->ij", v, D)
                W = beam(A, g)
                np.testing.assert_allclose(norm2(W), p, rtol=1e-7)
                known = ""
                if e == 0:
                    known = norm2(beam(np.einsum("n,nij->ij", key, D), g))
                    np.testing.assert_allclose(p, known, rtol=1e-7)
                    assert all(np.ptp((v * key)[j == i]) == 0 for i in range(4))
                if s == 0:
                    np.savez(f"case_{kind}_{e}.npz", F=F, U=U, W=W, v=v, noise=noise)
                w.writerow(
                    [
                        kind,
                        e,
                        s,
                        p,
                        l,
                        n,
                        d,
                        q,
                        start,
                        t,
                        known,
                        "".join(map(str, ((1 - v) / 2).astype(int))),
                    ]
                )
                file.flush()
