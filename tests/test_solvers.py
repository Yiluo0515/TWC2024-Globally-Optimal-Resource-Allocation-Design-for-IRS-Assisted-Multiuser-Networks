import unittest

import numpy as np

from irs_gbd.finite import benchmark
from irs_gbd.ideal import g, sample, update
from irs_gbd.reproduce import H, beam, channels, norm2, socp
from irs_gbd.stress import randomcase
from irs_gbd.thirtytwo import gram, make, search, val


class SolverChecks(unittest.TestCase):
    def test_socp_and_symmetry(self):
        A = channels(1, 2026)[2][0]
        p = norm2(beam(A, g))
        np.testing.assert_allclose(p, p[::-1], rtol=1e-7)
        np.testing.assert_allclose(p[0], socp(A[0], g), rtol=1e-5)

    def test_monotone_bound(self):
        A = sample(8, 0)
        C = A @ H(A)
        p = g / C.diagonal(axis1=1, axis2=2).real
        opt = norm2(beam(A, g))
        for _ in range(3):
            q = update(C, p)
            self.assertTrue(np.all(q >= p * (1 - 1e-8)))
            self.assertTrue(np.all(q.sum(1) <= opt * (1 + 1e-7)))
            p = q

    def test_gbd(self):
        rows = list(benchmark(8, 0))
        self.assertEqual(len(rows), 4)
        for *_, ub, lb in rows:
            self.assertAlmostEqual(lb / ub, 1, places=6)

    def test_known_solution(self):
        D, key, *_ = make(0, "mixed", 0)
        _v, p, l, *_ = search(D)
        self.assertAlmostEqual(p / val(gram(D, key))[0], 1, places=6)
        self.assertGreater(l / p, 0.999998)

    def test_budget_and_exhaustive(self):
        D = randomcase(8, 1)
        V = 1.0 - 2 * ((np.arange(128)[:, None] >> np.arange(7, -1, -1)) & 1)
        opt = val(gram(D, V)).min()
        for budget in (1, 1000):
            _, p, l, *_ = search(D, limit=budget)
            self.assertLessEqual(l, opt * (1 + 1e-7))
            self.assertGreaterEqual(p, opt * (1 - 1e-7))
        self.assertAlmostEqual(p / opt, 1, places=5)

    def test_gbd_master(self):
        from irs_gbd.gbd import gbd

        D = randomcase(8, 1)
        V = 1.0 - 2 * ((np.arange(128)[:, None] >> np.arange(7, -1, -1)) & 1)
        opt = val(gram(D, V)).min()
        for limit in (1, 1000):
            v, h, status, *_ = gbd(D, limit=limit, refine=True)
            for ub, lb in h:
                self.assertLessEqual(lb, opt * (1 + 1e-7))
                self.assertGreaterEqual(ub, opt * (1 - 1e-7))
            self.assertEqual(status, "node_limit" if limit == 1 else "closed")
            self.assertAlmostEqual(val(gram(D, v))[0] / h[-1][0], 1, places=6)
