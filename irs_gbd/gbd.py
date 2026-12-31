"""Generalized Benders decomposition for one-bit IRS phase optimization."""

import csv
import time

import numpy as np

from .ideal import g, update
from .reproduce import H, beam, norm2
from .stress import randomcase
from .thirtytwo import absolute, gram, make


def bound(C, r):
    p = g / C.diagonal(axis1=1, axis2=2).real
    for _ in range(r):
        p = update(C, p)
    return p.sum(1) * (1 - 1e-9)


def cut(C, P, Y):
    return 2 * P - np.einsum("ijk,kj->i", C, Y @ H(Y)).real


def gbd(D, r=2, rounds=10, limit=100000, tol=1e-6, refine=True):
    """Minimize BS power with one beamforming solve per outer iteration.

    D has shape (N, 4, 6) and contains noise-normalized channel contributions.
    The SINR target is 10 dB. The master uses r interference updates per node.
    With refine=True, surviving leaves also receive a five-update bound.
    rounds and limit cap outer iterations and master nodes, respectively.
    tol is the relative optimality tolerance.

    Return signs in input order, (UB, LB) history in watts, termination status,
    master nodes, additional prunes from cuts, and elapsed seconds.
    """
    if rounds < 1 or limit < 1 or r < 0:
        raise ValueError
    t = time.perf_counter()
    n = len(D)
    E = D[:, None] @ H(D[None, :])
    E = E + H(E)
    E[np.arange(n), np.arange(n)] = 0
    T = E.trace(axis1=2, axis2=3).real
    order = [np.argmax(abs(T).sum(1))]
    while len(order) < n:
        score = abs(T[order]).sum(0)
        score[order] = -1
        order.append(np.argmax(score))
    E = E[order][:, order]
    D = D[order]
    T = T[order][:, order]
    rem = absolute(E)
    V = np.random.default_rng(83).choice([-1.0, 1.0], (16, n))
    V[0] = 1
    for _ in range(3):
        for i in range(n):
            V[:, i] = np.where(V @ T[i] >= 0, 1.0, -1.0)
    V = np.unique(V * V[:, :1], axis=0)
    v = V[bound(gram(D, V), 2).argmin()]
    nodes = extra = 0
    ub = np.inf
    lb = 0.0
    history = []
    status = "round_limit"
    for it in range(rounds):
        A = np.einsum("i,ijk->jk", v, D)
        W = beam(A, g)
        P = float(norm2(W))
        Y = np.linalg.solve(A @ H(A), A @ W)
        if P < ub:
            ub = P
            best = v.copy()
        if it == 0:
            # First master: discard subtrees permanently against the incumbent.
            V = np.ones((1, 1))
            for k in range(1, n + 1):
                if nodes + len(V) > limit:
                    status = "node_limit"
                    break
                nodes += len(V)
                tail = (D[k:] @ H(D[k:])).sum(0) + rem[k:, k:].sum((0, 1)) / 2
                parts = []
                for m in range(0, len(V), 512):
                    B = V[m : m + 512]
                    cap = gram(D[:k], B) + tail
                    if k < n:
                        cross = (B @ E[:k, k:].reshape(k, -1)).reshape(
                            len(B), n - k, 4, 4
                        )
                        cap += absolute(cross).sum(1)
                    parts.append(cap)
                C = np.concatenate(parts)
                base = bound(C, r)
                L = np.maximum(base, cut(C, P, Y))
                threshold = ub * (1 - tol)
                extra += np.count_nonzero((base < threshold) & (L >= threshold))
                lb = max(lb, min(threshold, L.min()))
                if refine and k == n and lb < threshold:
                    alive = L < threshold
                    L[alive] = np.maximum(L[alive], bound(C[alive], 5))
                    lb = max(lb, min(threshold, L.min()))
                if k == n or lb >= threshold:
                    break
                V = V[L < threshold]
                V = np.column_stack([V.repeat(2, 0), np.tile([1.0, -1.0], len(V))])
        else:
            # All earlier cuts are retained in the pointwise maximum.
            new = cut(C, P, Y)
            extra += np.count_nonzero((L < ub * (1 - tol)) & (new >= ub * (1 - tol)))
            L = np.maximum(L, new)
            lb = max(lb, min(L.min(), ub * (1 - tol)))
        history.append((ub, lb))
        if status == "node_limit":
            break
        if lb >= ub * (1 - tol):
            status = "closed"
            break
        v = V[L.argmin()]
    return (
        best[np.argsort(order)],
        history,
        status,
        nodes,
        extra,
        time.perf_counter() - t,
    )


if __name__ == "__main__":
    with open("gbd.csv", "w") as f, open("gbd_trace.csv", "w") as tr:
        w = csv.writer(f)
        log = csv.writer(tr)
        w.writerow(
            [
                "kind",
                "eps",
                "seed",
                "updates",
                "rounds",
                "status",
                "nodes",
                "cut_prunes",
                "seconds",
                "UB",
                "LB",
                "gap",
                "signs",
            ]
        )
        log.writerow(["kind", "eps", "seed", "updates", "round", "UB", "LB"])
        for kind, e, count in [
            ("orthogonal", 0, 20),
            ("mixed", 0, 20),
            ("mixed", 0.01, 20),
            ("mixed", 0.05, 20),
            ("mixed", 0.1, 20),
            ("random", 0, 3),
        ]:
            for s in range(count):
                D = randomcase(32, s) if kind == "random" else make(s, kind, e)[0]
                for mode in ["adaptive"] if kind == "random" else [2, 5, "adaptive"]:
                    r = 2 if mode == "adaptive" else mode
                    v, h, status, n, extra, t = gbd(D, r, refine=mode == "adaptive")
                    u, l = h[-1]
                    w.writerow(
                        [
                            kind,
                            e,
                            s,
                            mode,
                            len(h),
                            status,
                            n,
                            extra,
                            t,
                            u,
                            l,
                            1 - l / u,
                            "".join(map(str, ((1 - v) / 2).astype(int))),
                        ]
                    )
                    for i, (a, b) in enumerate(h):
                        log.writerow([kind, e, s, mode, i + 1, a, b])
                    f.flush()
