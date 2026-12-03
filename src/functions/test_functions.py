"""Vérifie que chaque fonction vaut bien son minimum connu à l'optimum.
Lancer depuis la racine :  python -m unittest discover -s tests -v
(unittest = bibliothèque standard, pas besoin de pytest)"""
import unittest
import numpy as np
from src.functions import get_benchmark, SUITE
from src.functions.shifted import make_shift


def optimum_point(name, dim, prob):
    if name in ("rosenbrock", "levy"):
        return np.ones(dim)
    if name == "schwefel_2_26":
        return np.full(dim, 420.968746)
    if name.startswith("shifted_rot_"):
        return make_shift(name, dim, prob.lb, prob.ub)
    return np.zeros(dim)


class TestFunctions(unittest.TestCase):
    def test_valeur_a_l_optimum(self):
        for dim in (10, 30):
            for name in SUITE:
                with self.subTest(name=name, dim=dim):
                    prob = get_benchmark(name, dim)
                    x = optimum_point(name, dim, prob)
                    self.assertLess(abs(prob(x) - prob.f_opt), 1e-3 * max(1, dim))

    def test_aucun_point_aleatoire_sous_l_optimum(self):
        for name in SUITE:
            with self.subTest(name=name):
                prob = get_benchmark(name, 30)
                pop = prob.random_population(2000, np.random.default_rng(0))
                self.assertGreaterEqual(min(prob(p) for p in pop), prob.f_opt - 1e-6)

    def test_optimum_dans_les_bornes(self):
        for name in SUITE:
            with self.subTest(name=name):
                prob = get_benchmark(name, 30)
                x = optimum_point(name, 30, prob)
                self.assertTrue(np.all(x >= prob.lb) and np.all(x <= prob.ub))


if __name__ == "__main__":
    unittest.main()