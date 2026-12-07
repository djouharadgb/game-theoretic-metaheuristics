"""
Grouped GWO (GGWO)  -  Yang, Zhang, Yu, Shu et Fang, Energy Conversion and Management 133:427-443, 2017.

Idée du papier : la meute est séparée en deux groupes de taille FIXE,
  - un groupe de chasse coopérative, qui exploite (mouvement GWO guidé par les leaders) ;
  - un groupe d'éclaireurs aléatoires (random scouts), qui explore.
C'est l'idée la plus proche du mouvement Hawk "scout" de GWO-HD / GWO-AHD v2, mais la taille des
groupes n'est pas réglée par un jeu : elle est fixée à l'avance, et l'appartenance dépend du rang.

ATTENTION : le texte intégral (ScienceDirect, accès payant) n'a pas pu être consulté. Cette version
reconstruit l'algorithme à partir de la description publique (résumé + description reprise dans
le rapport) ; les choix suivants sont des HYPOTHÈSES :
  1. Groupe de chasse = les N - n_s meilleurs loups (alpha, beta, delta compris) : mouvement GWO
     standard (a : 2 -> 0 linéaire).
  2. Groupe d'éclaireurs = les n_s plus mauvais loups, n_s = round(scout_frac N), scout_frac = 0.3
     (même proportion initiale de Hawks que GWO-HD).
  3. Mouvement d'un éclaireur : saut autour d'un loup tiré au hasard, X_i = X_r - A |2 r1 X_r - X_i|,
     A ~ U(-2, 2), r1 ~ U(0, 1) (le mouvement scout de GWO-HD), ce qui permet de comparer directement
     "groupes fixes par rang" et "proportion réglée par un jeu".
Bibliothèques : numpy seulement.
"""
import numpy as np


def run(func, lb, ub, dim, pop_size=30, max_evals=15000, seed=0, scout_frac=0.3):
    rng = np.random.default_rng(seed)
    N = pop_size
    n_s = int(round(scout_frac * N))
    pos = rng.uniform(lb, ub, size=(N, dim))
    fit = np.array([func(p) for p in pos])
    n_evals = N
    best_f, best_x = fit.min(), pos[fit.argmin()].copy()
    n_iter = (max_evals - N) // N
    history = []
    for j in range(n_iter):
        a = 2.0 * (1.0 - j / n_iter)
        order = np.argsort(fit)
        leaders = pos[order[:3]]
        cand = []
        for lead in leaders:
            A = 2.0 * a * rng.random((N, dim)) - a
            C = 2.0 * rng.random((N, dim))
            cand.append(lead - A * np.abs(C * lead - pos))
        new = (cand[0] + cand[1] + cand[2]) / 3.0
        scouts = order[N - n_s:]
        if n_s:
            r = rng.integers(N - 1, size=n_s); r = r + (r >= scouts)
            As = rng.uniform(-2.0, 2.0, (n_s, 1)); r1 = rng.random((n_s, 1))
            new[scouts] = pos[r] - As * np.abs(2.0 * r1 * pos[r] - pos[scouts])
        pos = np.clip(new, lb, ub)
        fit = np.array([func(p) for p in pos])
        n_evals += N
        if fit.min() < best_f:
            best_f, best_x = fit.min(), pos[fit.argmin()].copy()
        history.append(best_f)
    return {"best_x": best_x, "best_f": float(best_f), "history": history, "n_evals": n_evals,
            "hawk_frac": [n_s / (N - 3)] * n_iter}
