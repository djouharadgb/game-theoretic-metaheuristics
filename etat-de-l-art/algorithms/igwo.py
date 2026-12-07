"""
IGWO  (Improved GWO avec la stratégie Dimension Learning-based Hunting, DLH)
Nadimi-Shahraki, Taghian et Mirjalili, Expert Systems with Applications 166:113917, 2021.
C'est l'optimiseur utilisé par kSV-IGWO (Afreen et al., KAIS 67:3631-3662, 2025).

Ce que l'on peut tester de kSV-IGWO sur notre banc d'essai :
  kSV-IGWO = (1) présélection de gènes par valeur de Shapley à noyau (kSV), (2) IGWO pour choisir un
  sous-ensemble de gènes, (3) classification par SVM. Les étapes (1) et (3) n'existent que pour la
  sélection de caractéristiques : nos fonctions de test n'ont ni caractéristiques, ni données, ni
  classifieur, et le jeu (Shapley) n'agit jamais pendant la recherche. La seule partie comparable à
  GWO-AHD est donc l'optimiseur IGWO, implémenté ici.

À chaque itération, pour chaque loup i :
  1. candidat GWO  : X_GWO = (X1 + X2 + X3) / 3  (formule standard, a : 2 -> 0 linéaire)
  2. rayon         : R_i = || X_i - X_GWO ||
     voisins       : N_i = { X_j : || X_i - X_j || <= R_i }
     candidat DLH  : X_DLH,d = X_i,d + r (X_n,d - X_r,d),  X_n voisin tiré dans N_i, X_r loup au hasard,
                     r ~ U(0,1) par variable
  3. sélection     : on garde le meilleur des deux candidats, et il remplace X_i seulement s'il est
                     meilleur (sélection gloutonne).
Une itération coûte 2N évaluations (deux candidats par loup).

Remarque (dynamique) : la sélection gloutonne garde des valeurs f(X_i) anciennes ; quand le paysage
change, elles ne sont plus à jour. C'est le comportement de l'algorithme publié (conçu pour le statique).
Bibliothèques : numpy seulement.
"""
import numpy as np


def run(func, lb, ub, dim, pop_size=30, max_evals=15000, seed=0):
    rng = np.random.default_rng(seed)
    N = pop_size
    pos = rng.uniform(lb, ub, size=(N, dim))
    fit = np.array([func(p) for p in pos])
    n_evals = N
    best_f, best_x = fit.min(), pos[fit.argmin()].copy()
    T = (max_evals - N) // (2 * N)
    history = []
    for t in range(T):
        a = 2.0 * (1.0 - t / T)
        leaders = pos[np.argsort(fit)[:3]]
        cand = []
        for lead in leaders:
            A = 2.0 * a * rng.random((N, dim)) - a
            C = 2.0 * rng.random((N, dim))
            cand.append(lead - A * np.abs(C * lead - pos))
        x_gwo = np.clip((cand[0] + cand[1] + cand[2]) / 3.0, lb, ub)
        R = np.linalg.norm(pos - x_gwo, axis=1)
        dist = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)
        x_dlh = np.empty_like(pos)
        for i in range(N):
            neigh = np.flatnonzero(dist[i] <= R[i])          # contient au moins i lui-même
            n = rng.choice(neigh)
            r = rng.integers(N)
            x_dlh[i] = pos[i] + rng.random(dim) * (pos[n] - pos[r])
        x_dlh = np.clip(x_dlh, lb, ub)
        f_gwo = np.array([func(p) for p in x_gwo])
        f_dlh = np.array([func(p) for p in x_dlh])
        n_evals += 2 * N
        use_gwo = f_gwo < f_dlh
        x_new = np.where(use_gwo[:, None], x_gwo, x_dlh)
        f_new = np.where(use_gwo, f_gwo, f_dlh)
        better = f_new < fit
        pos[better], fit[better] = x_new[better], f_new[better]
        m = min(f_gwo.min(), f_dlh.min())
        if m < best_f:
            best_f = m
            best_x = (x_gwo[f_gwo.argmin()] if f_gwo.min() <= f_dlh.min() else x_dlh[f_dlh.argmin()]).copy()
        history.append(best_f)
    return {"best_x": best_x, "best_f": float(best_f), "history": history, "n_evals": n_evals}
