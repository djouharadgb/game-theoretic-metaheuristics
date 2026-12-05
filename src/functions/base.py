"""Structure commune d'un problème de test (utilisée par toutes les fonctions)."""
from dataclasses import dataclass
from typing import Callable
import numpy as np


@dataclass(frozen=True)
class Benchmark:
    """Un problème de test : une fonction + ses bornes + son minimum connu.

    name   : nom court (ex. "rastrigin")
    func   : fonction f(x) -> float, x est un vecteur numpy de taille dim
    lb, ub : bornes inférieure et supérieure (mêmes pour toutes les dimensions)
    dim    : nombre de variables
    f_opt  : valeur du minimum global (pour calculer l'erreur = f(x) - f_opt)
    kind   : "unimodal", "multimodal" ou "hard"

    Les fonctions dynamiques (dynamic.py) ont la même interface ; is_dynamic et reset()
    existent ici aussi pour qu'une même boucle marche avec les deux sortes de fonctions.
    """
    name: str
    func: Callable[[np.ndarray], float]
    lb: float
    ub: float
    dim: int
    f_opt: float
    kind: str

    is_dynamic = False      # attribut de classe (pas un champ du dataclass)

    def reset(self):
        """Rien à faire : une fonction statique ne change pas entre deux runs."""

    def __call__(self, x) -> float:
        return float(self.func(np.asarray(x, dtype=float)))

    def random_population(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """n positions tirées uniformément dans [lb, ub]^dim."""
        return rng.uniform(self.lb, self.ub, size=(n, self.dim))

    def clip(self, x: np.ndarray) -> np.ndarray:
        """Ramène une position dans les bornes."""
        return np.clip(x, self.lb, self.ub)
