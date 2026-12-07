"""
GWO standard (Mirjalili et al., 2014) : algorithme de base.

Le fichier gwo.py d'origine n'est pas dans le dossier du projet ; cette version le reconstruit
avec exactement la même formule que gwo_move() de gwo-ahd-v3.py (leaders = 3 meilleurs de la
population courante, a décroît linéairement de 2 à 0, bornes par clip).
Bibliothèques : numpy seulement.
"""
import numpy as np


def run(func, lb, ub, dim, pop_size=30, max_evals=15000, seed=0):
    rng = np.random.default_rng(seed)
    pos = rng.uniform(lb, ub, size=(pop_size, dim))
    fit = np.array([func(p) for p in pos])
    n_evals = pop_size
    best_f, best_x = fit.min(), pos[fit.argmin()].copy()
    n_iter = (max_evals - pop_size) // pop_size
    history = []
    for j in range(n_iter):
        a = 2.0 * (1.0 - j / n_iter)
        leaders = pos[np.argsort(fit)[:3]]
        cand = []
        for lead in leaders:
            A = 2.0 * a * rng.random((pop_size, dim)) - a
            C = 2.0 * rng.random((pop_size, dim))
            cand.append(lead - A * np.abs(C * lead - pos))
        pos = np.clip((cand[0] + cand[1] + cand[2]) / 3.0, lb, ub)
        fit = np.array([func(p) for p in pos])
        n_evals += pop_size
        if fit.min() < best_f:
            best_f, best_x = fit.min(), pos[fit.argmin()].copy()
        history.append(best_f)
    return {"best_x": best_x, "best_f": float(best_f), "history": history, "n_evals": n_evals}
