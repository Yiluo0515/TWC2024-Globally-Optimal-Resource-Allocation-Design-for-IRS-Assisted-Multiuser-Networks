import csv

import numpy as np

from .ideal import g
from .reproduce import beam, noise, norm2
from .thirtytwo import gram, rnd, search, val


def randomcase(n, s):
    r = np.random.default_rng([2026, n, s])
    F = np.sqrt(0.001 * 25**-2.2 / 2) * (1 + rnd(r, (n, 6)))
    U = np.sqrt(0.001 * 10**-2.8 / 2) * (
        np.exp(
            -1j
            * np.pi
            * np.outer(np.sin(np.linspace(-np.pi / 2, np.pi / 2, 4)), np.arange(n))
        )
        + rnd(r, (4, n))
    )
    return U.T[:, :, None] * F[:, None, :] / np.sqrt(noise)


if __name__ == "__main__":
    with open("stress.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "N",
                "seed",
                "power_W",
                "lower_W",
                "nodes",
                "depth",
                "queries",
                "initial_W",
                "seconds",
                "gap",
                "signs",
            ]
        )
        for n in [16, 32]:
            for s in range(3):
                D = randomcase(n, s)
                v, p, l, k, d, q, u, t = search(D, limit=100000)
                if n == 16:
                    V = 1.0 - 2 * (
                        (np.arange(32768)[:, None] >> np.arange(15, -1, -1)) & 1
                    )
                    np.testing.assert_allclose(p, val(gram(D, V)).min(), rtol=1e-6)
                np.testing.assert_allclose(
                    p, norm2(beam(np.einsum("n,nij->ij", v, D), g)), rtol=1e-7
                )
                w.writerow(
                    [
                        n,
                        s,
                        p,
                        l,
                        k,
                        d,
                        q,
                        u,
                        t,
                        1 - l / p,
                        "".join(map(str, ((1 - v) / 2).astype(int))),
                    ]
                )
                f.flush()
