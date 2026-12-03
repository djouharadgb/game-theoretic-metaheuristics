"""Fonctions multimodales (beaucoup de minima locaux) : testent l'exploration."""
import numpy as np


def rastrigin(x):
    """F4 Rastrigin. Minimum 0 en x = 0. Bornes [-5.12, 5.12]."""
    return 10.0 * x.size + np.sum(x ** 2 - 10.0 * np.cos(2.0 * np.pi * x))


def ackley(x):
    """F5 Ackley. Minimum 0 en x = 0. Bornes [-32, 32].
    Grande zone presque plate avec un trou étroit au centre."""
    d = x.size
    t1 = -20.0 * np.exp(-0.2 * np.sqrt(np.sum(x ** 2) / d))
    t2 = -np.exp(np.sum(np.cos(2.0 * np.pi * x)) / d)
    return t1 + t2 + 20.0 + np.e


def griewank(x):
    """F6 Griewank. Minimum 0 en x = 0. Bornes [-600, 600]."""
    i = np.arange(1, x.size + 1)
    return np.sum(x ** 2) / 4000.0 - np.prod(np.cos(x / np.sqrt(i))) + 1.0


def schwefel_2_26(x):
    """F7 Schwefel 2.26. Minimum -418.9829 * D en x = (420.9687, ...). Bornes [-500, 500].
    Le minimum est loin du centre : pénalise les algorithmes biaisés vers le centre."""
    return -np.sum(x * np.sin(np.sqrt(np.abs(x))))


def levy(x):
    """F10 Levy. Minimum 0 en x = (1, ..., 1). Bornes [-10, 10]."""
    w = 1.0 + (x - 1.0) / 4.0
    term1 = np.sin(np.pi * w[0]) ** 2
    term2 = np.sum((w[:-1] - 1.0) ** 2 * (1.0 + 10.0 * np.sin(np.pi * w[:-1] + 1.0) ** 2))
    term3 = (w[-1] - 1.0) ** 2 * (1.0 + np.sin(2.0 * np.pi * w[-1]) ** 2)
    return term1 + term2 + term3
