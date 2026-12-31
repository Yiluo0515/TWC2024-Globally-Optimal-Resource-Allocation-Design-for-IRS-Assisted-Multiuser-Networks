"""Wu et al. arXiv:2302.12664v1, N=K=4, M=6, L=2."""

import itertools

import cvxpy as cp
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

bits = np.array(list(itertools.product([0, 1], repeat=4)))
sign = 1 - 2 * bits
db = lambda x: 10 * np.log10(x) + 30
H = lambda x: x.conj().swapaxes(-1, -2)
norm2 = lambda x: (abs(x) ** 2).sum(axis=(-1, -2))
noise = 10 ** ((-117 - 30) / 10)


def channels(n, seed):
    rng = np.random.default_rng(seed)

    def rice(los):
        shape = (n, *los.shape)
        return (
            los + (rng.normal(size=shape) + 1j * rng.normal(size=shape)) / np.sqrt(2)
        ) / np.sqrt(2)

    # Broadside BS-IRS, half-wavelength ULA. Rows of U are h_k^H.
    angle = np.linspace(-np.pi / 2, np.pi / 2, 4)
    F = np.sqrt(0.001 * 25**-2.2) * rice(np.ones((4, 6)))
    U = np.sqrt(0.001 * 10**-2.8) * rice(
        np.exp(-1j * np.pi * np.outer(np.sin(angle), np.arange(4)))
    )
    return F, U, (U[:, None] * sign[None, :, None, :]) @ F[:, None] / np.sqrt(noise)


def beam(A, g):
    # Unit-noise uplink dual. Update via leave-one-out MMSE receivers.
    B = A / np.linalg.norm(A, axis=-1, keepdims=True)
    gram = B[..., :, None, :] * B[..., :, :, None].conj()
    p = np.full(B.shape[:-1], float(g))
    for _ in range(500):
        R = p[..., None, None] * gram
        C = np.eye(6) + R.sum(axis=-3, keepdims=True) - R
        v = np.linalg.solve(C, B.conj()[..., None])[..., 0]
        new = g / (B * v).sum(axis=-1).real
        if np.max(abs(new / p - 1)) < 1e-10:
            break
        p = new
    else:
        raise RuntimeError("dual iteration failed")
    V = (v / np.linalg.norm(v, axis=-1, keepdims=True)).swapaxes(-1, -2)
    gain = abs(A @ V) ** 2
    D = (np.eye(4) * (1 + 1 / g) - 1) * gain
    q = np.linalg.solve(D, np.ones((*p.shape, 1)))[..., 0]
    W = V * np.sqrt(q[..., None, :])
    np.testing.assert_allclose(
        norm2(W), (new / (abs(A) ** 2).sum(-1)).sum(-1), rtol=2e-7
    )
    S = abs(A @ W) ** 2
    wanted = S.diagonal(axis1=-2, axis2=-1)
    np.testing.assert_allclose(wanted / (1 + S.sum(-1) - wanted), g, rtol=1e-7)
    return W


def socp(A, g):
    scale = np.linalg.norm(A, axis=1).min()
    w = cp.Variable((6, 4), complex=True)
    z = (A / scale) @ w
    cons = []
    for k in range(4):
        cons.extend(
            [
                cp.imag(z[k, k]) == 0,
                cp.norm(cp.hstack([z[k, j] for j in range(4) if j != k] + [1]))
                <= cp.real(z[k, k]) / np.sqrt(g),
            ]
        )
    obj = cp.Problem(cp.Minimize(cp.norm(w, "fro")), cons)
    return (obj.solve(solver="CLARABEL") / scale) ** 2


def decompose(A, g):
    # Finite master over 8 representatives. Evaluate a new primal only when selected.
    lower = np.zeros(8)
    upper = np.inf
    rows = []
    for _ in range(8):
        i = lower.argmin()
        W = beam(A[i], g)
        P = norm2(W)
        Y = np.linalg.solve(A[i] @ H(A[i]), A[i] @ W)
        if P < upper:
            upper, best = P, i
        lower = np.maximum(lower, 2 * P - norm2(H(A[:8]) @ Y))
        rows.append([i, P, lower.min(), upper])
        if lower.min() >= upper * (1 - 1e-7):
            return best, rows
    raise RuntimeError("master did not close")


if __name__ == "__main__":
    F, U, A = channels(100, 2026)
    curve = []
    for target in range(5, 16):
        g = 10 ** (target / 10)
        W = beam(A[:, :8], g)
        P = norm2(W)
        opt = P.min(1)
        rand = P.mean(1)
        curve.append(
            [target, db(opt.mean()), db(rand.mean()), db(opt).mean(), db(P).mean()]
        )
        if target == 10:
            full = beam(A, g)
            power = norm2(full)
            np.testing.assert_allclose(power, power[:, ::-1], rtol=1e-8)
            check = np.array([socp(a, g) for a in A[0]])
            err = np.max(abs(check / power[0] - 1))
            assert err < 1e-5
            logs = []
            for j, a in enumerate(A):
                i, rows = decompose(a, g)
                np.testing.assert_allclose(power[j, i], opt[j], rtol=1e-6)
                logs.extend([[j, t + 1, *r] for t, r in enumerate(rows)])
            print("SOCP max relative error", err, "mean steps", len(logs) / 100)
            print(curve[-1], power[0].argmin(), db(opt[0]))
            np.savez(
                "channels10.npz",
                F=F,
                U=U,
                W=full,
                bits=bits,
                noise_W=noise,
                power_W=power,
            )
            np.savetxt(
                "iterations.csv",
                logs,
                delimiter=",",
                header="sample,step,index,power_W,LB_W,UB_W",
                comments="",
                fmt=["%d"] * 3 + ["%.12g"] * 3,
            )
            np.savetxt(
                "example.csv",
                np.c_[bits, db(power[0]), db(check)],
                delimiter=",",
                header="b1,b2,b3,b4,dual_dBm,SOCP_dBm",
                comments="",
                fmt=["%d"] * 4 + ["%.8f"] * 2,
            )
    np.savetxt(
        "curve.csv",
        curve,
        delimiter=",",
        header="SINR_dB,opt_mean_W_to_dBm,random_mean_W_to_dBm,opt_mean_dBm,random_mean_dBm",
        comments="",
    )
    x, y, z, *_ = np.array(curve).T
    fig, ax = plt.subplots(figsize=(7, 4.3), layout="constrained")
    ax.plot(x, z, "o--", color="#b75124", label="Uniform random phase")
    ax.plot(x, y, "s-", color="#006b76", label="Global optimum")
    ax.set(
        xlabel="Required SINR per user (dB)",
        ylabel="Mean transmit power (dBm)",
        title="4 IRS elements  /  1 bit  /  100 channel realizations",
    )
    ax.grid(alpha=0.2)
    ax.legend()
    fig.savefig("curve.png", dpi=180)
