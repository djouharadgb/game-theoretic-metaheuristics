"""Jeu de fonctions de test commun à tous les algorithmes.

Utilisation :
    from src.functions import get_benchmark, SUITE
    prob = get_benchmark("rastrigin", dim=30)
    prob(x)                 # valeur de f en x
    prob.lb, prob.ub        # bornes
    prob.f_opt              # minimum connu (erreur = f(x) - f_opt)

    for name in SUITE: ...  # liste des noms dans l'ordre du plan
"""
from .base import Benchmark
from .unimodal import sphere, schwefel_2_22, rosenbrock
from .multimodal import rastrigin, ackley, griewank, schwefel_2_26, levy
from .shifted import shifted_rotated

# nom -> (fonction, lb, ub, f_opt en fonction de dim, type)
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

# Ordre du plan d'expérience : pilote (6 premières) puis le reste
PILOT = ["sphere", "rosenbrock", "rastrigin", "ackley", "schwefel_2_26", "shifted_rot_rastrigin"]
SUITE = ["sphere", "schwefel_2_22", "rosenbrock",
         "rastrigin", "ackley", "griewank", "schwefel_2_26", "levy",
         "shifted_rot_rastrigin", "shifted_rot_ackley", "shifted_rot_griewank"]


def get_benchmark(name: str, dim: int) -> Benchmark:
    """Construit le problème `name` en dimension `dim`."""
    if name not in _BASE:
        raise KeyError(f"Fonction inconnue : {name}. Disponibles : {sorted(_BASE)}")
    func, lb, ub, f_opt, kind = _BASE[name]
    if name.startswith("shifted_rot_"):
        func, _, _ = shifted_rotated(func, name, dim, lb, ub)
    return Benchmark(name=name, func=func, lb=lb, ub=ub, dim=dim, f_opt=f_opt(dim), kind=kind)
