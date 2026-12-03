"""Fonctions unimodales (un seul minimum) : testent l'exploitation et la vitesse."""
import numpy as np


def sphere(x):
    """F1 Sphere. Minimum 0 en x = 0. Bornes [-100, 100]."""
    return np.sum(x ** 2)


def schwefel_2_22(x):
    """F2 Schwefel 2.22. Minimum 0 en x = 0. Bornes [-10, 10]."""
    a = np.abs(x)
    return np.sum(a) + np.prod(a)


def rosenbrock(x):
    """F3 Rosenbrock. Minimum 0 en x = (1, ..., 1). Bornes [-30, 30].
    Vallée étroite et courbée : facile à trouver, difficile à suivre."""
    return np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2)
