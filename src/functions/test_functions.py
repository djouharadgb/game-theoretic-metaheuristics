"""Vérifie que chaque fonction vaut bien son minimum connu à l'optimum.
Lancer depuis la racine :  python -m unittest discover -s tests -v
(unittest = bibliothèque standard, pas besoin de pytest)"""
import unittest
import numpy as np
from src.functions import get_benchmark, SUITE, STATIC, DYNAMIC, dim_for
from src.functions.shifted import make_shift
from src.functions.dynamic import chaos


def optimum_point(name, dim, prob):
    if name in ("rosenbrock", "levy"):
        return np.ones(dim)
    if name == "schwefel_2_26":
        return np.full(dim, 420.968746)
    if name.startswith("shifted_rot_"):
        return make_shift(name, dim, prob.lb, prob.ub)
    return np.zeros(dim)


class TestFunctions(unittest.TestCase):
    """Fonctions statiques."""

    def test_suite_equilibree(self):
        self.assertEqual(SUITE, STATIC)
        kinds = [get_benchmark(n, 10).kind for n in STATIC]
        self.assertEqual((kinds.count("unimodal"), kinds.count("multimodal"), kinds.count("hard")), (2, 2, 2))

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


POP = 20
TIMES = (0, 1, 37, 49, 50, 51, 200, 499)       # inclut les changements à 50


class TestDynamicFunctions(unittest.TestCase):
    """Fonctions dynamiques : le minimum dépend de t = n_evals // pop_size."""

    def problems(self, dims=(2, 10, 30)):
        for name in DYNAMIC:
            for dim in sorted({dim_for(name, d) for d in dims}):
                yield name, dim, get_benchmark(name, dim, pop_size=POP)

    def test_valeur_a_l_optimum(self):
        for name, dim, prob in self.problems():
            for t in TIMES:
                with self.subTest(name=name, dim=dim, t=t):
                    self.assertAlmostEqual(prob.value(prob.optimum(t), t), prob.f_opt_at(t), places=6)

    def test_aucun_point_aleatoire_sous_l_optimum(self):
        rng = np.random.default_rng(0)
        for name, dim, prob in self.problems():
            for t in TIMES:
                with self.subTest(name=name, dim=dim, t=t):
                    pop = prob.random_population(1000, rng)
                    # quelques points tout près de l'optimum : les plus dangereux
                    pop = np.vstack([pop, prob.clip(prob.optimum(t) + rng.normal(0, 0.01, (200, dim)))])
                    self.assertGreaterEqual(min(prob.value(p, t) for p in pop), prob.f_opt_at(t) - 1e-6)

    def test_optimum_dans_les_bornes(self):
        for name, dim, prob in self.problems():
            for t in range(0, 600, 7):
                x = prob.optimum(t)
                with self.subTest(name=name, dim=dim, t=t):
                    self.assertEqual(x.shape, (dim,))
                    self.assertTrue(np.all(x >= prob.lb) and np.all(x <= prob.ub))

    def test_le_minimum_bouge(self):
        for name, dim, prob in self.problems(dims=(10,)):
            with self.subTest(name=name):
                self.assertGreater(np.linalg.norm(prob.optimum(0) - prob.optimum(75)), 1e-3)

    def test_changements_par_paliers(self):
        """jumping_rastrigin et moving_peaks ne changent qu'aux multiples de 50."""
        for name in ("jumping_rastrigin", "moving_peaks"):
            prob = get_benchmark(name, 10, pop_size=POP)
            with self.subTest(name=name):
                np.testing.assert_array_equal(prob.optimum(0), prob.optimum(49))
                np.testing.assert_array_equal(prob.optimum(50), prob.optimum(99))
                self.assertFalse(np.array_equal(prob.optimum(49), prob.optimum(50))
                                 and prob.f_opt_at(49) == prob.f_opt_at(50))

    def test_chaos_valeur_du_papier(self):
        """Papier : à i = 200, minimum ≈ -449.99 en (-49.3788, 49.2427)."""
        prob = get_benchmark("chaos", 2, pop_size=POP)
        self.assertAlmostEqual(chaos(-49.3788, 49.2427, 200), -449.99, places=2)
        self.assertAlmostEqual(prob.f_opt_at(200), -449.99, places=2)
        np.testing.assert_allclose(prob.optimum(200), [-49.3788, 49.2427], atol=0.01)

    def test_chaos_seulement_en_2d(self):
        with self.assertRaises(ValueError):
            get_benchmark("chaos", 10, pop_size=POP)
        self.assertEqual(dim_for("chaos", 30), 2)
        self.assertEqual(dim_for("moving_sphere", 30), 30)

    def test_pop_size_obligatoire(self):
        with self.assertRaises(ValueError):
            get_benchmark("moving_sphere", 10)

    def test_le_temps_avance_avec_le_compteur(self):
        for name, dim, prob in self.problems(dims=(10,)):
            with self.subTest(name=name):
                x = prob.optimum(0)
                self.assertEqual(prob.t, 0)
                for _ in range(POP - 1):
                    prob(x)
                self.assertEqual(prob.t, 0)
                prob(x)
                self.assertEqual(prob.t, 1)
                for _ in range(3 * POP):
                    prob(x)
                self.assertEqual((prob.n_evals, prob.t), (4 * POP, 4))
                # prob(x) utilise bien le temps courant
                self.assertEqual(prob(prob.optimum(4)), prob.value(prob.optimum(4), 4))
                self.assertEqual(prob.f_opt, prob.f_opt_at(4))

    def test_reset(self):
        for name, dim, prob in self.problems(dims=(10,)):
            with self.subTest(name=name):
                for _ in range(3 * POP):
                    prob(prob.random_population(1, np.random.default_rng(1))[0])
                prob.reset()
                self.assertEqual((prob.n_evals, prob.t), (0, 0))
                self.assertEqual(len(prob.error_curve()), 0)
                self.assertEqual(prob.offline_error(), 0.0)

    def test_determinisme(self):
        """Deux objets créés séparément donnent exactement le même scénario."""
        x = np.full(10, 0.3)
        for name in DYNAMIC:
            d = dim_for(name, 10)
            a, b = get_benchmark(name, d, pop_size=POP), get_benchmark(name, d, pop_size=7)
            with self.subTest(name=name):
                for t in (0, 120, 260):     # ordre différent pour b : le résultat ne doit pas changer
                    np.testing.assert_array_equal(a.optimum(t), b.optimum(t))
                for t in (260, 0, 120):
                    self.assertEqual(a.value(x[:d], t), b.value(x[:d], t))

    def test_erreur_hors_ligne(self):
        """Toujours à l'optimum -> erreur 0 ; jamais à l'optimum -> erreur > 0."""
        for name, dim, prob in self.problems(dims=(10,)):
            with self.subTest(name=name):
                prob.reset()
                for _ in range(5 * POP):
                    prob(prob.optimum(prob.t))
                self.assertAlmostEqual(prob.offline_error(), 0.0, places=6)
                self.assertEqual(len(prob.error_curve()), 5)
                prob.reset()
                x = prob.optimum(0)
                for _ in range(120 * POP):       # point figé : l'erreur apparaît quand l'optimum bouge
                    prob(x)
                self.assertGreater(prob.offline_error(), 0.0)
                self.assertTrue(np.all(prob.error_curve() >= -1e-9))


if __name__ == "__main__":
    unittest.main()
