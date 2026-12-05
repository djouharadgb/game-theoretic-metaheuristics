"""Fonctions dynamiques : le paysage (et donc le minimum) change au cours du temps.

Le temps t ne vient PAS de l'algorithme : il est déduit du nombre d'évaluations,
        t = n_evals // pop_size
c.-à-d. t = 0 pendant l'évaluation de la population initiale, puis t = numéro de
l'itération (une itération = pop_size évaluations). On peut donc lancer GWO et GWO-HD
sans les modifier. Il faut seulement :
    - donner pop_size à get_benchmark(...)
    - appeler prob.reset() avant CHAQUE run (remet le compteur et l'historique à zéro)

Comme pour shifted.py, tout l'aléatoire (positions, sauts, pics) est FIXE : graine
déterminée par le nom de la fonction et la dimension. Tous les runs voient le même
scénario, seul l'algorithme change.

Mesure de performance : sur une fonction dynamique, le meilleur f(x) trouvé depuis le
début n'a pas de sens (le minimum bouge). On utilise l'erreur hors ligne (offline error,
Branke 2001) : à chaque évaluation, erreur du meilleur point trouvé DEPUIS LE DERNIER
CHANGEMENT, moyennée sur tout le run. Le problème la calcule lui-même :
    prob.offline_error()   -> un nombre (plus petit = mieux)
    prob.error_curve()     -> erreur courante à la fin de chaque itération (pour les courbes)

Fonctions (toutes à minimiser) :
    chaos              : fonction du papier (2 variables seulement), change à chaque itération
    moving_sphere      : Sphere dont le minimum glisse lentement en ligne droite
    jumping_rastrigin  : Rastrigin dont le minimum saute ailleurs toutes les 50 itérations
    oscillating_ackley : Ackley dont le minimum oscille (sinus) autour du centre
    moving_peaks       : Moving Peaks simplifié (Branke) : 10 cônes dont hauteur, largeur
                         et position changent toutes les 50 itérations
"""
import zlib
from functools import lru_cache
import numpy as np


def _rng(name: str, dim: int):
    return np.random.default_rng(zlib.crc32(f"{name}-{dim}".encode()))


def _reflect(y, a, b):
    """Replie y dans [a, b] (comme une balle qui rebondit sur les bords)."""
    w = b - a
    z = np.mod(y - a, 2.0 * w)
    return a + np.where(z > w, 2.0 * w - z, z)


# ----------------------------------------------------------------------------
# Classe commune
# ----------------------------------------------------------------------------
class DynamicBenchmark:
    """Problème dynamique. Même interface que Benchmark (prob(x), lb, ub, dim, f_opt,
    kind, random_population, clip) + le temps et les mesures propres au dynamique.

    Les sous-classes définissent :
        value(x, t)    : f(x) au temps t (sans compter d'évaluation)
        optimum(t)     : position du minimum au temps t
        f_opt_at(t)    : valeur du minimum au temps t
        change_period  : nombre d'itérations entre deux changements (1 = change à chaque itération)
    """
    kind = "dynamic"
    is_dynamic = True
    change_period = 1

    def __init__(self, name: str, lb: float, ub: float, dim: int, pop_size: int):
        if pop_size is None or pop_size < 1:
            raise ValueError("Une fonction dynamique a besoin de pop_size (t = n_evals // pop_size)")
        self.name, self.lb, self.ub, self.dim, self.pop_size = name, lb, ub, dim, int(pop_size)
        self.reset()

    # --- temps -----------------------------------------------------------------
    def reset(self):
        """À appeler avant chaque run : remet t à 0 et efface l'historique."""
        self.n_evals = 0
        self._best_since_change = np.inf   # meilleur f(x) depuis le dernier changement
        self._last_epoch = -1
        self._sum_err = 0.0                # somme des erreurs (pour l'erreur hors ligne)
        self._curve = []                   # erreur courante à la fin de chaque itération

    @property
    def t(self) -> int:
        """Temps courant = numéro de l'itération en cours."""
        return self.n_evals // self.pop_size

    @property
    def f_opt(self) -> float:
        """Minimum au temps courant (change avec t)."""
        return self.f_opt_at(self.t)

    def _epoch(self, t):
        return t // self.change_period

    # --- évaluation ------------------------------------------------------------
    def __call__(self, x) -> float:
        t = self.t
        fx = float(self.value(np.asarray(x, dtype=float), t))
        # nouvelle période ? -> le meilleur trouvé avant ne compte plus
        if self._epoch(t) != self._last_epoch:
            self._best_since_change = np.inf
            self._last_epoch = self._epoch(t)
        self.n_evals += 1
        self._best_since_change = min(self._best_since_change, fx)
        self._sum_err += self._best_since_change - self.f_opt_at(t)
        if self.n_evals % self.pop_size == 0:          # fin de l'itération t
            self._curve.append(self._best_since_change - self.f_opt_at(t))
        return fx

    # --- mesures ---------------------------------------------------------------
    def offline_error(self) -> float:
        """Erreur hors ligne : moyenne, sur toutes les évaluations du run, de
        (meilleur f depuis le dernier changement) - f_opt(t)."""
        return self._sum_err / max(1, self.n_evals)

    def error_curve(self) -> np.ndarray:
        """Erreur courante à la fin de chaque itération (indice 0 = population initiale)."""
        return np.array(self._curve)

    # --- comme Benchmark -------------------------------------------------------
    def random_population(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.uniform(self.lb, self.ub, size=(n, self.dim))

    def clip(self, x: np.ndarray) -> np.ndarray:
        return np.clip(x, self.lb, self.ub)

    def __repr__(self):
        return f"{type(self).__name__}(name={self.name!r}, dim={self.dim}, pop_size={self.pop_size}, t={self.t})"


# ----------------------------------------------------------------------------
# 1. Chaos (papier)
# ----------------------------------------------------------------------------
def chaos(x1, x2, i):
    """Chaos_i(x1, x2) = (x1²+x2²)/100 - (x2+i) sin(√|x1+x2+i|) - (x1-i) sin(√|x1-x2-i|).
    Fonctionne aussi sur des tableaux (pour la recherche du minimum)."""
    return ((x1 ** 2 + x2 ** 2) / 100.0
            - (x2 + i) * np.sin(np.sqrt(np.abs(x1 + x2 + i)))
            - (x1 - i) * np.sin(np.sqrt(np.abs(x1 - x2 - i))))


@lru_cache(maxsize=None)
def _chaos_min(i: int):
    """Minimum de Chaos_i sur [-100, 100]^2, calculé numériquement (pas de formule) :
    grille de pas 0.25, puis on zoome autour des 40 meilleurs points de la grille."""
    g = np.linspace(-100.0, 100.0, 801)
    X, Y = np.meshgrid(g, g)
    Z = chaos(X, Y, i)
    idx = np.argsort(Z, axis=None)[:40]
    cx, cy = X.flat[idx].copy(), Y.flat[idx].copy()         # 40 candidats
    ox, oy = (a.ravel() for a in np.meshgrid(np.linspace(-1, 1, 21), np.linspace(-1, 1, 21)))
    rows = np.arange(len(cx))
    h = 0.5
    for _ in range(12):                                     # 12 zooms : précision ~1e-7
        px = np.clip(cx[:, None] + h * ox, -100.0, 100.0)   # (40, 441) points autour de chaque candidat
        py = np.clip(cy[:, None] + h * oy, -100.0, 100.0)
        k = chaos(px, py, i).argmin(axis=1)
        cx, cy = px[rows, k], py[rows, k]
        h /= 4.0
    vals = chaos(cx, cy, i)
    b = int(vals.argmin())
    return np.array([cx[b], cy[b]]), float(vals[b])


class Chaos(DynamicBenchmark):
    """Fonction Chaos du papier, i = t (numéro de l'itération). 2 variables, [-100, 100]^2.
    Le minimum bouge à chaque itération ; il est calculé numériquement (et mis en cache).
    Ex. papier : i = 200 -> minimum ≈ -449.99 en (-49.3788, 49.2427)."""
    change_period = 1

    def __init__(self, dim: int, pop_size: int):
        if dim != 2:
            raise ValueError("chaos n'est définie que pour dim = 2 (fonction du papier)")
        super().__init__("chaos", -100.0, 100.0, 2, pop_size)

    def value(self, x, t):
        return chaos(x[0], x[1], t)

    def optimum(self, t):
        return _chaos_min(int(t))[0]

    def f_opt_at(self, t):
        return _chaos_min(int(t))[1]


# ----------------------------------------------------------------------------
# 2. Moving Sphere : le minimum glisse lentement
# ----------------------------------------------------------------------------
class MovingSphere(DynamicBenchmark):
    """f(x) = Σ (x - o(t))², o(t) = o0 + v·t, replié dans les 80 % centraux de [-100, 100].
    Vitesse |v| = 0.2 par itération (0.1 % de l'intervalle). Minimum 0 en x = o(t)."""
    change_period = 1
    speed = 0.2

    def __init__(self, dim: int, pop_size: int):
        super().__init__("moving_sphere", -100.0, 100.0, dim, pop_size)
        r = _rng("moving_sphere", dim)
        self._o0 = r.uniform(0.8 * self.lb, 0.8 * self.ub, size=dim)
        d = r.normal(size=dim)
        self._v = self.speed * d / np.linalg.norm(d)

    def optimum(self, t):
        return _reflect(self._o0 + self._v * t, 0.8 * self.lb, 0.8 * self.ub)

    def value(self, x, t):
        return np.sum((x - self.optimum(t)) ** 2)

    def f_opt_at(self, t):
        return 0.0


# ----------------------------------------------------------------------------
# 3. Jumping Rastrigin : le minimum saute toutes les 50 itérations
# ----------------------------------------------------------------------------
class JumpingRastrigin(DynamicBenchmark):
    """f(x) = Rastrigin(x - o_k), k = t // 50. Chaque o_k est tiré (graine fixe) dans les
    80 % centraux de [-5.12, 5.12]. Minimum 0 en x = o_k."""
    change_period = 50

    def __init__(self, dim: int, pop_size: int):
        super().__init__("jumping_rastrigin", -5.12, 5.12, dim, pop_size)

    def optimum(self, t):
        k = int(t) // self.change_period
        return _rng(f"jumping_rastrigin-{k}", self.dim).uniform(0.8 * self.lb, 0.8 * self.ub, size=self.dim)

    def value(self, x, t):
        z = x - self.optimum(t)
        return 10.0 * z.size + np.sum(z ** 2 - 10.0 * np.cos(2.0 * np.pi * z))

    def f_opt_at(self, t):
        return 0.0


# ----------------------------------------------------------------------------
# 4. Oscillating Ackley : le minimum oscille
# ----------------------------------------------------------------------------
class OscillatingAckley(DynamicBenchmark):
    """f(x) = Ackley(x - o(t)), o_j(t) = A sin(2π t / T + φ_j), A = 16 (moitié de la borne),
    T = 100 itérations, phases φ_j fixes. Minimum 0 en x = o(t). Bornes [-32, 32]."""
    change_period = 1
    A, T = 16.0, 100

    def __init__(self, dim: int, pop_size: int):
        super().__init__("oscillating_ackley", -32.0, 32.0, dim, pop_size)
        self._phi = _rng("oscillating_ackley", dim).uniform(0.0, 2.0 * np.pi, size=dim)

    def optimum(self, t):
        return self.A * np.sin(2.0 * np.pi * t / self.T + self._phi)

    def value(self, x, t):
        z = x - self.optimum(t)
        d = z.size
        t1 = -20.0 * np.exp(-0.2 * np.sqrt(np.sum(z ** 2) / d))
        t2 = -np.exp(np.sum(np.cos(2.0 * np.pi * z)) / d)
        return t1 + t2 + 20.0 + np.e

    def f_opt_at(self, t):
        return 0.0


# ----------------------------------------------------------------------------
# 5. Moving Peaks (Branke, version simplifiée)
# ----------------------------------------------------------------------------
class MovingPeaks(DynamicBenchmark):
    """Moving Peaks simplifié (Branke 1999, scénario 2), écrit pour la MINIMISATION :
        f(x) = - max_k [ H_k - W_k ||x - c_k|| ]       (10 cônes, bornes [0, 100])
    Toutes les 50 itérations : H_k += 7·N(0,1) dans [30, 70], W_k += 1·N(0,1) dans [1, 12],
    c_k bouge d'une distance 1 dans une direction au hasard (rebond sur les bords).
    Minimum = -max_k H_k, au sommet du pic le plus haut."""
    change_period = 50
    n_peaks, h_sev, w_sev, shift = 10, 7.0, 1.0, 1.0

    def __init__(self, dim: int, pop_size: int):
        super().__init__("moving_peaks", 0.0, 100.0, dim, pop_size)
        self._rng_peaks = _rng("moving_peaks", dim)
        r = self._rng_peaks
        self._states = [(r.uniform(30, 70, self.n_peaks),                          # hauteurs
                         r.uniform(1, 12, self.n_peaks),                           # largeurs
                         r.uniform(self.lb, self.ub, (self.n_peaks, dim)))]        # centres

    def _state(self, t):
        k = int(t) // self.change_period
        r = self._rng_peaks
        while len(self._states) <= k:            # on calcule les périodes dans l'ordre (déterministe)
            h, w, c = self._states[-1]
            h = np.clip(h + self.h_sev * r.normal(size=h.shape), 30, 70)
            w = np.clip(w + self.w_sev * r.normal(size=w.shape), 1, 12)
            d = r.normal(size=c.shape)
            d = self.shift * d / np.linalg.norm(d, axis=1, keepdims=True)
            c = _reflect(c + d, self.lb, self.ub)
            self._states.append((h, w, c))
        return self._states[k]

    def value(self, x, t):
        h, w, c = self._state(t)
        return -np.max(h - w * np.linalg.norm(c - x, axis=1))

    def optimum(self, t):
        h, _, c = self._state(t)
        return c[int(np.argmax(h))].copy()

    def f_opt_at(self, t):
        return -float(np.max(self._state(t)[0]))


DYNAMIC_CLASSES = {
    "chaos": Chaos,
    "moving_sphere": MovingSphere,
    "jumping_rastrigin": JumpingRastrigin,
    "oscillating_ackley": OscillatingAckley,
    "moving_peaks": MovingPeaks,
}
