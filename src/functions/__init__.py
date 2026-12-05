"""Jeu de fonctions de test commun à tous les algorithmes.

Utilisation (fonctions statiques) :
    from src.functions import get_benchmark, SUITE
    prob = get_benchmark("rastrigin", dim=30)
    prob(x)                 # valeur de f en x
    prob.lb, prob.ub        # bornes
    prob.f_opt              # minimum connu (erreur = f(x) - f_opt)

    for name in SUITE: ...  # les 6 fonctions statiques retenues

Utilisation (fonctions dynamiques, voir dynamic.py) :
    from src.functions import get_benchmark, DYNAMIC, dim_for
    prob = get_benchmark("moving_sphere", dim=10, pop_size=30)   # pop_size obligatoire
    prob.reset()            # avant CHAQUE run
    ... lancer l'algorithme sur prob ...
    prob.offline_error()    # erreur hors ligne (la mesure à comparer)
    prob.error_curve()      # erreur courante à chaque itération (courbes)
    dim_for("chaos", 10)    # -> 2 : chaos n'existe qu'en 2 variables
"""
from .base import Benchmark
from .unimodal import sphere, schwefel_2_22, rosenbrock
from .multimodal import rastrigin, ackley, griewank, schwefel_2_26, levy
from .shifted import shifted_rotated
from .dynamic import DynamicBenchmark, DYNAMIC_CLASSES

# nom -> (fonction, lb, ub, f_opt en fonction de dim, type)
# Toutes les définitions sont gardées (utilisables à la main), mais SUITE n'en garde que 6.
_BASE = {
    "sphere":        (sphere,        -100.0, 100.0, lambda d: 0.0,                "unimodal"),
    "schwefel_2_22": (schwefel_2_22,  -10.0,  10.0, lambda d: 0.0,                "unimodal"),
    "rosenbrock":    (rosenbrock,     -30.0,  30.0, lambda d: 0.0,                "unimodal"),
    "rastrigin":     (rastrigin,       -5.12,  5.12, lambda d: 0.0,               "multimodal"),
    "ackley":        (ackley,         -32.0,  32.0, lambda d: 0.0,                "multimodal"),
    "griewank":      (griewank,      -600.0, 600.0, lambda d: 0.0,                "multimodal"),
    "schwefel_2_26": (schwefel_2_26, -500.0, 500.0, lambda d: -418.982887272433799807913601398 * d, "multimodal"),
    "levy":          (levy,           -10.0,  10.0, lambda d: 0.0,                "multimodal"),
}

# Fonctions décalées + tournées (le minimum n'est plus au centre)
_SHIFTED = ["rastrigin", "ackley", "griewank"]
for _n in _SHIFTED:
    _BASE[f"shifted_rot_{_n}"] = (_BASE[_n][0], _BASE[_n][1], _BASE[_n][2],
                                  _BASE[_n][3], "hard")

# Jeu équilibré : 2 unimodales, 2 multimodales, 2 difficiles (décalées + tournées)
#   sphere / rosenbrock           : exploitation (bol simple, vallée étroite)
#   rastrigin / schwefel_2_26     : exploration (minima réguliers, minimum loin du centre ; papier)
#   shifted_rot_rastrigin/ackley  : minimum hors du centre + variables mélangées
STATIC = ["sphere", "rosenbrock",
          "rastrigin", "schwefel_2_26",
          "shifted_rot_rastrigin", "shifted_rot_ackley"]

# Fonctions dynamiques : 2 qui changent à chaque itération (chaos du papier, oscillation),
# 1 qui dérive lentement, 2 qui changent brusquement toutes les 50 itérations.
DYNAMIC = list(DYNAMIC_CLASSES)

SUITE = list(STATIC)            # utilisé par le notebook : statiques uniquement
ALL = STATIC + DYNAMIC
PILOT = ["sphere", "rastrigin", "schwefel_2_26", "shifted_rot_rastrigin"]

# Fonctions qui n'existent qu'en une seule dimension
FIXED_DIM = {"chaos": 2}


def dim_for(name: str, dim: int) -> int:
    """Dimension à utiliser pour `name` (chaos : toujours 2)."""
    return FIXED_DIM.get(name, dim)


def is_dynamic(name: str) -> bool:
    return name in DYNAMIC_CLASSES


def get_benchmark(name: str, dim: int, pop_size: int = None):
    """Construit le problème `name` en dimension `dim`.
    Pour une fonction dynamique, pop_size est obligatoire (t = n_evals // pop_size)."""
    if name in DYNAMIC_CLASSES:
        return DYNAMIC_CLASSES[name](dim, pop_size)
    if name not in _BASE:
        raise KeyError(f"Fonction inconnue : {name}. Disponibles : {sorted(_BASE) + DYNAMIC}")
    func, lb, ub, f_opt, kind = _BASE[name]
    if name.startswith("shifted_rot_"):
        func, _, _ = shifted_rotated(func, name, dim, lb, ub)
    return Benchmark(name=name, func=func, lb=lb, ub=ub, dim=dim, f_opt=f_opt(dim), kind=kind)
