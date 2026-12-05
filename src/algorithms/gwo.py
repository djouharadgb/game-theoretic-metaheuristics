"""
GWO : Grey Wolf Optimizer standard (Mirjalili, Mirjalili & Lewis, 2014)

Idée : chaque loup est une solution candidate. Les 3 meilleurs sont les leaders
(alpha, beta, delta) ; tous les autres loups (omega) se déplacent vers une position
moyenne guidée par ces 3 leaders. Le paramètre a décroît de 2 à 0 : au début |A| peut
dépasser 1 (exploration), à la fin |A| < 1 (exploitation).

Formules (pour chaque leader p parmi alpha, beta, delta) :
    A = 2 a r1 - a            C = 2 r2            (r1, r2 aléatoires dans [0,1])
    D = | C X_p - X_i |       X_k = X_p - A D
    X_i(t+1) = (X_1 + X_2 + X_3) / 3
"""
import numpy as np


# calcule la prochaine position de chaque loup
def gwo_move(x, leaders, a, rng):  # (pos des loups, pos des leaders, a, rng)
    """Formule GWO standard : moyenne des 3 positions X1, X2, X3 guidées par alpha, beta, delta.
    x : (P, D) positions ; leaders : (3, D) ; renvoie les nouvelles positions (P, D)."""
    P, D = x.shape                              # P = nb de loups, D = nb de variables du problème
    cand = []
    for lead in leaders:                        # alpha, beta, delta
        A = 2.0 * a * rng.random((P, D)) - a    # A = 2a r1 - a
        C = 2.0 * rng.random((P, D))            # C = 2 r2
        Dist = np.abs(C * lead - x)             # D = |C X_p - X_i|
        cand.append(lead - A * Dist)            # X_k = X_p - A D
    return (cand[0] + cand[1] + cand[2]) / 3.0


def run(func, lb, ub, dim, pop_size=30, max_evals=15000, seed=0):
    """Lance GWO. `func(x)` prend un vecteur numpy et renvoie un float (à minimiser).

    Renvoie un dictionnaire :
      best_x, best_f   : meilleure solution trouvée
      history          : meilleure valeur (best-so-far) à la fin de chaque itération
      n_evals          : nombre d'évaluations de la fonction utilisées
    """
    rng = np.random.default_rng(seed)

    # --- initialisation : positions aléatoires dans [lb, ub] ---
    pos = rng.uniform(lb, ub, size=(pop_size, dim))
    fit = np.array([func(p) for p in pos])
    n_evals = pop_size

    best_f, best_x = fit.min(), pos[fit.argmin()].copy()
    n_iter = (max_evals - pop_size) // pop_size     # budget en évaluations -> nb d'itérations
    history = []

    for j in range(n_iter):
        a = 2.0 * (1.0 - j / n_iter)                # a décroît linéairement de 2 vers 0

        # --- leaders alpha, beta, delta : les 3 meilleurs de la population courante ---
        leaders = pos[np.argsort(fit)[:3]]

        # --- déplacement de tous les loups ---
        pos = gwo_move(pos, leaders, a, rng)
        pos = np.clip(pos, lb, ub)                  # on reste dans les bornes

        # --- évaluation ---
        fit = np.array([func(p) for p in pos])
        n_evals += pop_size
        if fit.min() < best_f:
            best_f, best_x = fit.min(), pos[fit.argmin()].copy()

        history.append(best_f)

    return {"best_x": best_x, "best_f": float(best_f), "history": history, "n_evals": n_evals}
