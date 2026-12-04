"""
rep_dynamic.py
==============
Dynamique du réplicateur d'EGGO (Wang et al., 2025) appliquée au Grey Wolf Optimizer.

Idée
----
Dans GWO standard, chaque loup calcule trois positions candidates, une par leader :
    X1 (guidée par alpha), X2 (guidée par beta), X3 (guidée par delta)
et prend leur moyenne fixe (1/3, 1/3, 1/3).

Ici, ces trois comportements sont les STRATÉGIES S1, S2, S3 d'un jeu évolutionnaire.
Le vecteur y = (y1, y2, y3) donne la part de chaque stratégie (somme = 1).
À chaque itération :
    1. chaque loup tire une stratégie m avec la probabilité y[m] et se déplace vers X_m ;
    2. on mesure le gain h_m de chaque stratégie (amélioration moyenne de fitness) ;
    3. on construit la matrice de gains H (Éq. 2 de l'article) ;
    4. on met à jour y par la dynamique du réplicateur (Éq. 1), discrétisée par Euler ;
    5. plancher delta = 1e-6 puis renormalisation (anti-absorption, comme dans l'article).

Trois modes pour pouvoir faire des comparaisons équitables (même budget d'évaluations) :
    'gwo'   : GWO standard (moyenne de X1, X2, X3)
    'fixed' : échantillonnage de stratégie avec y fixe = (1/3, 1/3, 1/3)  -> groupe de contrôle
    'egt'   : échantillonnage avec y mis à jour par le réplicateur        -> méthode proposée

Acceptation gloutonne (on garde la nouvelle position seulement si elle est meilleure) dans
les trois modes, pour que la seule différence soit le mécanisme étudié.
"""
import numpy as np


# ----------------------------------------------------------------------------------
# Briques de la dynamique du réplicateur
# ----------------------------------------------------------------------------------
def payoff_matrix(h):
    """Matrice de gains H (Éq. 2 de l'article), construite à partir de h = (h1, h2, h3)."""
    h1, h2, h3 = h
    h12 = (h1 + h2) / 2.0
    h23 = (h2 + h3) / 2.0
    h123 = (h1 + h2 + h3) / 3.0
    return np.array([[h1,   h12,  h123],
                     [h12,  h2,   h23],
                     [h123, h23,  h3]])


def replicator_step(y, h, eta=1.0, delta=1e-6):
    """Un pas d'Euler de la dynamique du réplicateur (Éq. 1).

    y_m(t+1) = y_m(t) + eta * y_m(t) * ( (H y)_m - y^T H y )

    - (H y)_m   : gain de la stratégie m face au mélange actuel
    - y^T H y   : gain moyen de la population
    - eta       : pas de temps (l'article utilise 1)
    Puis plancher delta et renormalisation pour que sum(y) = 1.
    """
    H = payoff_matrix(h)
    Hy = H @ y
    avg = y @ Hy
    y_new = y + eta * y * (Hy - avg)
    y_new = np.maximum(y_new, delta)
    return y_new / y_new.sum()


def strategy_payoffs(strat, gain, n_strat=3):
    """Gain moyen par stratégie, normalisé par le maximum (pour être indépendant de l'échelle).

    strat : tableau (N,) de la stratégie utilisée par chaque loup
    gain  : tableau (N,) de l'amélioration de chaque loup (>= 0)
    """
    h = np.zeros(n_strat)
    for m in range(n_strat):
        mask = strat == m
        if mask.any():
            h[m] = gain[mask].mean()
    if h.max() > 0:
        h = h / h.max()
    return h


# ----------------------------------------------------------------------------------
# Algorithme principal
# ----------------------------------------------------------------------------------
def egt_gwo(f, dim, lb, ub, n_wolves=30, max_iter=500, mode="egt",
            eta=1.0, delta=1e-6, seed=None):
    """GWO avec dynamique du réplicateur sur les stratégies alpha / beta / delta.

    Paramètres
    ----------
    f        : fonction objectif (prend un vecteur numpy 1-D, renvoie un scalaire à minimiser)
    dim      : dimension du problème
    lb, ub   : bornes (scalaires)
    n_wolves : taille de la population
    max_iter : nombre d'itérations
    mode     : 'gwo' | 'fixed' | 'egt'
    eta      : pas d'Euler (1.0 = article)
    delta    : plancher des proportions (1e-6 = article)
    seed     : graine aléatoire

    Retour
    ------
    dict avec :
        best_x  : meilleure position trouvée
        best_f  : meilleure fitness trouvée
        curve   : meilleure fitness à chaque itération, tableau (max_iter,)
        y_hist  : historique des proportions y, tableau (max_iter, 3)
    """
    if mode not in ("gwo", "fixed", "egt"):
        raise ValueError("mode doit être 'gwo', 'fixed' ou 'egt'")

    rng = np.random.default_rng(seed)
    N = n_wolves

    X = rng.uniform(lb, ub, (N, dim))
    F = np.array([f(x) for x in X])
    y = np.ones(3) / 3.0

    curve = np.empty(max_iter)
    y_hist = np.empty((max_iter, 3))

    for t in range(max_iter):
        # leaders : alpha, beta, delta
        order = np.argsort(F)
        leaders = X[order[:3]].copy()                      # (3, dim)
        a = 2.0 * (1.0 - t / max_iter)                     # 2 -> 0

        # trois positions candidates par loup (X1, X2, X3), calculées en une fois
        A = 2.0 * a * rng.random((3, N, dim)) - a
        C = 2.0 * rng.random((3, N, dim))
        cands = leaders[:, None, :] - A * np.abs(C * leaders[:, None, :] - X[None, :, :])

        if mode == "gwo":
            X_new = cands.mean(axis=0)                     # moyenne fixe (1/3, 1/3, 1/3)
            strat = None
        else:
            strat = rng.choice(3, size=N, p=y)             # stratégie de chaque loup
            X_new = cands[strat, np.arange(N)]

        X_new = np.clip(X_new, lb, ub)
        F_new = np.array([f(x) for x in X_new])
        improved = F_new < F

        # mise à jour de y par le réplicateur
        if mode == "egt":
            gain = np.where(improved, F - F_new, 0.0)      # amélioration (>= 0)
            h = strategy_payoffs(strat, gain)
            y = replicator_step(y, h, eta=eta, delta=delta)

        # acceptation gloutonne
        X[improved] = X_new[improved]
        F[improved] = F_new[improved]

        curve[t] = F.min()
        y_hist[t] = y

    i_best = int(np.argmin(F))
    return {"best_x": X[i_best].copy(), "best_f": float(F[i_best]),
            "curve": curve, "y_hist": y_hist}


if __name__ == "__main__":
    # petit test rapide sur la fonction Sphere
    sphere = lambda x: float(np.sum(x ** 2))
    for mode in ("gwo", "fixed", "egt"):
        r = egt_gwo(sphere, dim=10, lb=-100, ub=100, n_wolves=30,
                    max_iter=100, mode=mode, seed=0)
        print(f"{mode:6s} best_f = {r['best_f']:.3e}   y_final = {np.round(r['y_hist'][-1], 3)}")