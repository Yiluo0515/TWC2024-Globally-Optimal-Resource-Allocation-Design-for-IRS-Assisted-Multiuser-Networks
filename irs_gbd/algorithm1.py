"""Diagnostic implementation of Wu et al. (16)-(21), plus a separate finite-domain repair."""

import csv

import cvxpy as cp
import numpy as np

from .reproduce import beam, bits, channels, db, noise, norm2, sign


def primal(G, U, g, feas=False, cap=None):
    X = cp.Variable((4, 4), complex=True)
    W = cp.Variable((6, 4), complex=True)
    S = cp.Variable((4, 4), hermitian=True)
    T = cp.Variable((4, 4), hermitian=True)
    Z = U @ X
    slack = cp.Variable(4, nonneg=True) if feas else np.zeros(4)
    C = []
    for k in range(4):
        C.extend(
            [
                cp.norm(cp.hstack([Z[k, j] for j in range(4) if j != k] + [1]))
                - cp.real(Z[k, k]) / np.sqrt(g)
                <= slack[k],
                cp.imag(Z[k, k]) == 0,
            ]
        )
    L = cp.bmat([[S, X, G], [X.H, T, W.H], [G.conj().T, W, np.eye(6)]])
    if cap is not None:
        C.append(cp.real(cp.trace(T)) <= cap)
    C.extend([L >> 0, cp.real(cp.trace(S)) <= norm2(G)])
    objective = cp.sum(slack) if feas else cp.sum_squares(cp.abs(W))
    prob = cp.Problem(cp.Minimize(objective), C)
    try:
        prob.solve(solver="CLARABEL", max_iter=250)
    except cp.SolverError:
        prob.solve(solver="SCS", eps=1e-6, max_iters=30000)
    if prob.status == cp.INFEASIBLE and not feas:
        return primal(G, U, g, True, cap)
    if W.value is None:
        raise RuntimeError(prob.status)
    # CVXPY complex PSD dual has half the real inner-product normalization.
    Q = 2 * C[-2].dual_value
    return (
        prob.status,
        feas,
        prob.value,
        Q,
        np.linalg.norm(X.value - G @ W.value),
        np.trace(T.value).real,
        float(C[-1].dual_value),
    )


def master(cuts):
    # b_n=1 selects pi. The other one-hot entry is 1-b_n.
    b = cp.Variable(4, boolean=True)
    eta = cp.Variable(nonneg=True)
    cons = [a + c @ b <= (0 if feas else eta) for a, c, feas in cuts]
    p = cp.Problem(cp.Minimize(eta), cons)
    p.solve(solver="HIGHS", mip_rel_gap=0.0)
    return int(np.rint(b.value) @ [8, 4, 2, 1]), p.value


def raw(F, U, g, ref, cap=None):
    cuts = []
    seen = set()
    i = 0
    ub = np.inf
    for t in range(1, 18):
        if i in seen:
            return "repeated phase"
        seen.add(i)
        status, feas, p, Q, res, tr, q = primal(sign[i, :, None] * F, U, g, cap=cap)
        # (17) evaluated at the current primal/dual pair: only G changes.
        # Trace bound is constant for unit modulus. Anchor via assumed strong duality.
        c = 4 * np.real(np.sum(F * Q[8:, :4].T, axis=1))
        a = p - c @ bits[i]
        cuts.append((a, c, feas))
        if not feas:
            ub = min(ub, p)
        j, lb = master(cuts)
        excess = np.max(a + bits @ c - (0 if feas else ref))
        yield [
            t,
            i,
            status,
            feas,
            p,
            ref[i],
            res,
            tr,
            q,
            np.linalg.norm(Q[4:8, 4:8]),
            excess,
            lb,
            ub,
            j,
        ]
        if ub - lb <= 1e-7:
            return
        i = j


def repaired(A, g, ref):
    # Logic-based Benders cut: eta >= P_i (1 - HammingDistance(b,b_i)).
    # Add the globally flipped counterpart as well.
    cuts = []
    i = 0
    ub = np.inf
    for t in range(1, 9):
        p = float(norm2(beam(A[i], g)))
        if p < ub:
            ub, best = p, i
        for k in (i, 15 - i):
            cuts.append((p * (1 - bits[k].sum()), -p * sign[k], False))
        j, lb = master(cuts)
        assert lb <= ref.min() + 1e-6
        yield [t, i, p, lb, ub, best]
        if ub - lb <= 1e-7:
            return
        i = j


if __name__ == "__main__":
    # Normalize F and U independently and rescale beamformer power back to watts.
    f, u, A = channels(100, 2026)
    sf = np.linalg.norm(f[0]) / np.sqrt(4)
    su = np.linalg.norm(u[0]) / np.sqrt(4)
    unit = noise / (sf * su) ** 2
    ref = norm2(beam(A[0], 10)) / unit
    print("W per normalized unit", unit, "optimum", ref.min(), db(ref.min() * unit))
    for name, header, rows in [
        (
            "raw",
            "step,index,status,feasibility,objective,reference,X_error,trace_T,q,Q22_norm,max_cut_excess,LB,UB,next",
            raw(f[0] / sf, u[0] / su, 10, ref),
        ),
        (
            "repair",
            "step,index,power,LB,UB,best",
            repaired(A[0] * np.sqrt(unit), 10, ref),
        ),
    ]:
        with open(name + ".csv", "w") as out:
            out.write(header + "\n")
            for row in rows:
                print(row)
                csv.writer(out).writerow(row)
        if name == "repair":
            np.testing.assert_allclose(row[4], ref.min(), rtol=1e-6)
    # Independent sensitivity test at 0000. Zero-forcing is feasible for all 16.
    F = f[0] / sf
    U = u[0] / su
    cap = 1.01 * 10 * norm2(np.linalg.pinv(U @ (sign[:, :, None] * F))).max()
    with open("bounded.csv", "w") as out:
        out.write(
            "cap,step,index,status,feasibility,objective,reference,X_error,trace_T,q,Q22_norm,max_cut_excess,LB,UB,next\n"
        )
        csv.writer(out).writerow([cap, *next(raw(F, U, 10, ref, cap))])
