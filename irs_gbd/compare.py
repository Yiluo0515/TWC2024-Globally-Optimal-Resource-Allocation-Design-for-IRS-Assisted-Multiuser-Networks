import csv
import time

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull

from .reproduce import H, bits, sign

B = bits[:8, 1:].astype(float)
Z = np.c_[B, np.ones(8)]
tol = 1e-6
clock = time.perf_counter


def lp(*a, **kw):
    r = linprog(
        *a,
        **kw,
        options={
            "mip_rel_gap": 0.0,
            "primal_feasibility_tolerance": 1e-9,
            "dual_feasibility_tolerance": 1e-9,
        },
    )
    if not r.success:
        raise RuntimeError(r.message)
    return r


def affine(i, F, W, p):
    G = sign[i, :, None] * F
    Y = np.linalg.solve(G @ H(G), G @ W)
    R = ((G @ H(G)) * (Y @ H(Y)).T).real
    # Negative pair terms times XOR bounded below by coefficient times sum of flips.
    np.fill_diagonal(R, 0)
    slope = 4 * np.minimum(R, 0).sum(1)[1:]
    return np.r_[slope * sign[i, 1:], p + slope @ B[i]]


def master(C, mip=False):
    C = np.array(C)
    return lp(
        [0, 0, 0, 1],
        np.c_[C[:, :3], -np.ones(len(C))],
        -C[:, 3],
        bounds=[(0, 1)] * 3 + [(0, None)],
        integrality=[1, 1, 1, 0] if mip else None,
    )


def separate(C, x, j):
    # Perspective formulation of conv(P|bj=0 union P|bj=1).
    # Each branch has scaled (b,eta,weight), with weights summing to one.
    C = np.array(C)
    D = np.vstack(
        [
            np.c_[C[:, :3], -np.ones(len(C)), C[:, 3]],
            np.c_[np.eye(3), np.zeros(3), -np.ones(3)],
        ]
    )
    E = np.eye(5)[[0, 1, 2, 4]]
    A = np.vstack([np.c_[E, E], np.eye(10)[j], np.eye(10)[5 + j] - np.eye(10)[9]])
    r = lp(
        [0, 0, 0, 1, 0] * 2,
        np.kron(np.eye(2), D),
        np.zeros(2 * len(D)),
        A,
        np.r_[x, 1, 0, 0],
    )
    return r.fun, r.eqlin.marginals[:4]


def run(mode, cuts, p, log):
    C = []
    seen = set()
    i = 0
    ub = np.inf
    ns = nl = 0
    start = clock()
    while True:
        if i is not None:
            seen.add(i)
            C.append(cuts[i])
            ub = min(ub, p[i])
        r = master(C, mode == "MILP")
        nl += 1
        x = r.x[:3]
        lb = r.fun
        log.append([mode, nl, i, *x, lb, ub, ns])
        assert lb <= min(p) + tol
        if ub - lb <= tol * min(p):
            break
        frac = np.minimum(x, 1 - x)
        if max(frac) < 1e-7:
            i = int(x.round() @ [4, 2, 1])
            if i in seen:
                break
            continue
        i = None
        if mode == "Split" and nl < 100:
            for j in np.argsort(-frac):
                if frac[j] < 1e-7:
                    continue
                val, c = separate(C, x, j)
                ns += 1
                if val > lb + 1e-8:
                    assert max(Z @ c - p) < tol
                    C.append(c)
                    break
            else:
                break
            continue
        # LP baseline: nearest unseen vertex, until all cuts available.
        if len(seen) == 8:
            break
        i = min(
            (k for k in range(8) if k not in seen),
            key=lambda k: np.linalg.norm(B[k] - x),
        )
    return [
        len(seen),
        nl,
        ns,
        len(C) - len(seen),
        lb,
        ub,
        (min(p) - lb) / min(p),
        (ub - min(p)) / min(p),
        1000 * (clock() - start),
    ]


if __name__ == "__main__":
    data = np.load("channels10.npz")
    F, W, P = data["F"], data["W"], data["power_W"]
    lp([1])
    out = []
    traces = []
    for s in range(100):
        unit = P[s, 0]
        p = P[s, :8] / unit
        start = clock()
        cuts = np.array(
            [affine(i, F[s], W[s, i] / np.sqrt(unit), p[i]) for i in range(8)]
        )
        gen = 1000 * (clock() - start)
        assert (Z @ cuts.T - p[:, None]).max() < tol
        np.testing.assert_allclose((Z @ cuts.T).diagonal(), p, atol=1e-7)
        for mode in ["MILP", "LP", "Split"]:
            trace = []
            out.append([s, mode, *run(mode, cuts, p, trace), gen, p.min(), unit])
            traces.extend([[s, *t] for t in trace])
        start = clock()
        eq = ConvexHull(np.c_[B, p]).equations
        eq = eq[eq[:, 3] < -1e-10]
        hull = eq[:, [0, 1, 2, 4]] / (-eq[:, 3, None])
        np.testing.assert_allclose((Z @ hull.T).max(1), p, atol=1e-7)
        r = master(hull)
        assert abs(r.fun - min(p)) < tol
        out.append(
            [
                s,
                "Hull",
                8,
                1,
                0,
                len(hull),
                r.fun,
                min(p),
                0,
                0,
                1000 * (clock() - start),
                0,
                min(p),
                unit,
            ]
        )
        if s == 0:
            np.savetxt(
                "facets.csv",
                hull,
                delimiter=",",
                header="b2,b3,b4,constant",
                comments="",
            )
    for file, head, rows in [
        (
            "results",
            "sample,mode,queries,masters,separations,extra_cuts,lb,ub,relative_lb_gap,relative_ub_gap,master_ms,all8_affine_ms,opt,unit_W",
            out,
        ),
        ("trace", "sample,mode,step,query,b2,b3,b4,lb,ub,separations", traces),
    ]:
        with open(file + ".csv", "w") as f:
            f.write(head + "\n")
            csv.writer(f).writerows(rows)
    for m in ["MILP", "LP", "Split", "Hull"]:
        a = np.array([r[2:] for r in out if r[1] == m])
        print(
            m,
            np.mean(a, 0)[:10],
            sum((a[:, 6] + a[:, 7]) <= tol),
            np.median(a[:, 8]),
            np.max(a[:, 6]),
        )
