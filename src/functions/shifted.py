"""Versions décalées (shifted) et tournées (rotated) des fonctions de base.

Pourquoi : dans les fonctions classiques le minimum est en x = 0, au centre de l'espace.
GWO déplace les loups vers la moyenne de 3 leaders, donc il trouve trop facilement le
centre. On déplace donc le minimum (shift) et on mélange les variables (rotation).

Le décalage et la rotation sont FIXES : générés avec une graine déterminée par le nom
de la fonction et la dimension. Tout le monde obtient exactement les mêmes.
        f_shifted(x) = f(x - o)          f_rotated(x) = f(M (x - o))
Le minimum se trouve alors en x = o, avec la même valeur que la fonction de base.
"""
import zlib
import numpy as np


def _rng(name: str, dim: int):
    return np.random.default_rng(zlib.crc32(f"{name}-{dim}".encode()))


def make_shift(name: str, dim: int, lb: float, ub: float) -> np.ndarray:
    """Vecteur de décalage o, dans les 80 % centraux de l'intervalle."""
    return _rng(name + "-shift", dim).uniform(0.8 * lb, 0.8 * ub, size=dim)


def make_rotation(name: str, dim: int) -> np.ndarray:
    """Matrice de rotation orthogonale M (décomposition QR d'une matrice aléatoire)."""
    a = _rng(name + "-rot", dim).normal(size=(dim, dim))
    q, r = np.linalg.qr(a)
    return q * np.sign(np.diag(r))      # signe corrigé pour une matrice uniforme


def shifted(func, name: str, dim: int, lb: float, ub: float):
    """Renvoie (f_shifted, o)."""
    o = make_shift(name, dim, lb, ub)
    return (lambda x: func(x - o)), o


def shifted_rotated(func, name: str, dim: int, lb: float, ub: float):
    """Renvoie (f_shifted_rotated, o, M)."""
    o = make_shift(name, dim, lb, ub)
    m = make_rotation(name, dim)
    return (lambda x: func(m @ (x - o))), o, m
