"""
EGGO  (Enhanced Greylag Goose Optimization, Wang et al., Biomimetics 10(8):545, 2025)

GGO (El-kenawy et al., 2023) + jeu évolutionnaire sur trois stratégies de suivi du leader.

Population divisée en deux groupes :
  - groupe d'exploration (n1 oies) ;
  - groupe d'exploitation (n2 oies), guidé par trois sentinelles.
Itération t (T = nb total d'itérations) :
    a = 2 (1 - t/T),  A = 2 a r1 - a,  C = 2 r2,  z = (1 - t/T)^2          (éq. 9)
  Groupe d'exploration (i = 1..n1) :
    t pair, r3 < 0.5, |A| < 1 : X(t+1) = X* - A |C X* - X|                   (éq. 7)
    t pair, r3 < 0.5, |A| >= 1 : X(t+1) = w1 tr Y1 Xp1 + z w2 tr Y2 (Xp2 - Xp3)
                                          + (1 - z) w3 tr Y3 (X - Xp1)        (éq. 8)
    t pair, r3 >= 0.5        : X(t+1) = w4 |X* - X| e^{b l} cos(2 pi l) + 2 w1 (r4 + r5) X*   (éq. 10)
    t impair                 : mouvement vers Flock1 (éq. 13, voir HYPOTHÈSE 4)
  Groupe d'exploitation :
    t pair   : X_k = X_sentinelle_k - A_k |C_k X_sentinelle_k - X|, X(t+1) = (X1 + X2 + X3) / 3   (éq. 11-12)
    t impair : éq. 13
  Jeu (éq. 1-3) : le groupe d'exploration est coupé en 3 parts ; h(s_m) = moyenne cumulée de
    Y_m^j g_m^j (g_m = qualité moyenne de la part m) ; H[m,k] = (h_m + h_k)/2 ;
    Y_m <- Y_m + Y_m (H_m Y - Y^T H Y)  (Euler, dt = 1) ; Y_m >= 1e-6 ; renormalisation.
  Regroupement dynamique : si le meilleur ne change pas pendant 2 itérations, n1 += 1, n2 -= 1.
  Mutation / réinitialisation partielle + recherche locale autour des meilleurs.

HYPOTHÈSES (non précisées dans le papier, ou ambiguës dans le texte publié) :
  1. Minimisation : le gain d'une part est sa qualité normalisée g = (f_max - f_moy_part) / (f_max - f_min)
     (dans [0, 1], plus grand = meilleur), au lieu de la fitness brute.
  2. X* (leader, "P") et Flock1 = meilleur loup de la population COURANTE (toujours réévaluée,
     donc valable aussi en dynamique). Sentinelles = les 3 meilleurs de la population courante.
  3. Répartition initiale n1 = n2 = N/2 ; tirage aléatoire des membres de chaque groupe à chaque
     itération ; bornes 3 <= n2, n1 <= N - 3 (le regroupement ne fait qu'augmenter n1, comme dans le papier).
  4. Éq. 13 : D n'est pas défini dans le papier ; on prend D ~ U(0,1) par variable, w ~ U(0,2),
     et le sens "vers Flock1" décrit dans le texte : X(t+1) = X + D (1+z) w (X_Flock1 - X).
  5. |A| est un scalaire par oie (le test |A| < 1 du pseudo-code porte sur un nombre).
  6. b = 1 (constante de la spirale, valeur non donnée ; même valeur que WOA).
  7. Mutation : à chaque itération, les n_mut = 10 % plus mauvaises oies de l'itération précédente
     sont réinitialisées uniformément ; recherche locale : la plus mauvaise oie restante est remplacée
     par X* + N(0, sigma), sigma = écart-type de la population par variable. Ainsi une itération
     coûte exactement N évaluations (comme GWO et GWO-AHD).
Bibliothèques : numpy seulement.
"""
import numpy as np


def run(func, lb, ub, dim, pop_size=30, max_evals=15000, seed=0,
        b=1.0,                 # HYPOTHÈSE 6
        stall=2,               # papier : 2 itérations sans progrès -> n1 += 1
        mut_frac=0.1,          # HYPOTHÈSE 7
        y_floor=1e-6):         # papier
    rng = np.random.default_rng(seed)
    N = pop_size
    pos = rng.uniform(lb, ub, size=(N, dim))
    fit = np.array([func(p) for p in pos])
    n_evals = N
    best_f, best_x = fit.min(), pos[fit.argmin()].copy()
    T = (max_evals - N) // N
    n1 = N // 2                                  # HYPOTHÈSE 3
    Y = np.full(3, 1.0 / 3.0)                    # proportions initiales uniformes
    h_sum = np.zeros(3)                          # somme cumulée des Y_m g_m (éq. 3)
    last_best, n_stall = best_f, 0
    history, Y_hist, n1_hist = [], [], []

    for t in range(1, T + 1):
        a = 2.0 * (1.0 - t / T)
        z = (1.0 - t / T) ** 2
        order = np.argsort(fit)
        Xstar = pos[order[0]]
        sentries = pos[order[:3]]
        perm = rng.permutation(N)
        g_expl, g_expo = perm[:n1], perm[n1:]

        # --- jeu évolutionnaire sur les 3 stratégies (éq. 1-3) ---
        parts = np.array_split(g_expl, 3)
        f_max, f_min = fit.max(), fit.min()
        span = f_max - f_min if f_max > f_min else 1.0
        g = np.array([(f_max - fit[p].mean()) / span if len(p) else 0.0 for p in parts])
        h_sum += Y * g
        h = h_sum / t
        H = (h[:, None] + h[None, :]) / 2.0                  # éq. 2
        Y = Y + Y * (H @ Y - Y @ H @ Y)                      # éq. 1, Euler dt = 1
        Y = np.maximum(Y, y_floor); Y = Y / Y.sum()

        new = pos.copy()
        even = (t % 2 == 0)
        # --- groupe d'exploration ---
        for i in g_expl:
            X = pos[i]
            if even:
                r3 = rng.random()
                A = 2.0 * a * rng.random() - a
                if r3 < 0.5:
                    if abs(A) < 1.0:                                       # éq. 7
                        C = 2.0 * rng.random(dim)
                        new[i] = Xstar - A * np.abs(C * Xstar - X)
                    else:                                                  # éq. 8
                        p1, p2, p3 = pos[rng.choice(N, 3, replace=False)]
                        w1, w2, w3 = rng.uniform(0, 2, 3)
                        tr = rng.random()
                        new[i] = (w1 * tr * Y[0] * p1 + z * w2 * tr * Y[1] * (p2 - p3)
                                  + (1.0 - z) * w3 * tr * Y[2] * (X - p1))
                else:                                                      # éq. 10
                    w1, w4 = rng.uniform(0, 2, 2)
                    l = rng.uniform(-1, 1)
                    r4, r5 = rng.random(2)
                    new[i] = (w4 * np.abs(Xstar - X) * np.exp(b * l) * np.cos(2 * np.pi * l)
                              + 2.0 * w1 * (r4 + r5) * Xstar)
            else:                                                          # éq. 13
                D = rng.random(dim); w = rng.uniform(0, 2)
                new[i] = X + D * (1.0 + z) * w * (Xstar - X)
        # --- groupe d'exploitation ---
        for i in g_expo:
            X = pos[i]
            if even:                                                       # éq. 11-12
                cand = []
                for s in sentries:
                    A = 2.0 * a * rng.random(dim) - a
                    C = 2.0 * rng.random(dim)
                    cand.append(s - A * np.abs(C * s - X))
                new[i] = (cand[0] + cand[1] + cand[2]) / 3.0
            else:                                                          # éq. 13
                D = rng.random(dim); w = rng.uniform(0, 2)
                new[i] = X + D * (1.0 + z) * w * (Xstar - X)

        # --- mutation / réinitialisation partielle + recherche locale (HYPOTHÈSE 7) ---
        n_mut = max(1, int(round(mut_frac * N)))
        worst = order[::-1]
        new[worst[:n_mut]] = rng.uniform(lb, ub, size=(n_mut, dim))
        sigma = pos.std(axis=0) + 1e-12
        new[worst[n_mut]] = Xstar + rng.normal(0.0, 1.0, dim) * sigma

        pos = np.clip(new, lb, ub)
        fit = np.array([func(p) for p in pos])
        n_evals += N
        if fit.min() < best_f:
            best_f, best_x = fit.min(), pos[fit.argmin()].copy()

        # --- regroupement dynamique ---
        if best_f < last_best:
            last_best, n_stall = best_f, 0
        else:
            n_stall += 1
            if n_stall >= stall:
                n1, n_stall = min(n1 + 1, N - 3), 0
        history.append(best_f); Y_hist.append(Y.copy()); n1_hist.append(n1)

    return {"best_x": best_x, "best_f": float(best_f), "history": history, "n_evals": n_evals,
            "Y": np.array(Y_hist), "n1": n1_hist}
