"""
GWO-EPD  (Zhang et al., Scientific Reports 16:3351, 2026 ; en ligne le 23/12/2025)
"An improved Grey Wolf Optimizer based on mutation operator, evolutionary population dynamics,
 and nonlinear population size reduction strategy".

Trois modifications du GWO :
  1. Opérateur de mutation (remplace X(t+1) = (X1 + X2 + X3) / 3) :
        Xavg = (X1 + X2 + X3) / 3
        |A| >= 1 (exploration)   : X(t+1) = Xavg + r3 (X_rand1 - X_rand2)   (rand1 != rand2 != i)
        |A| <  1 (exploitation)  : X(t+1) = Xavg + B R (X_alpha - Xavg),   B = b NFE / MaxNFE, b = 1.5
  2. Dynamique évolutionnaire de population (EPD) : à la fin de chaque itération, la fraction
     k = 0.25 la plus mauvaise est replacée :
        q = q_ini + (q_end - q_ini) NFE / MaxNFE
        r4 < q : X = X + (X_alpha - R2 X)        sinon : X = lb + (ub - lb) R3
  3. Réduction non linéaire de la taille de population (NPSR) :
        N_{G+1} = round(N0 (1 - n1 (NFE / MaxNFE)^n2)),  n1 = 0.8, n2 = 3   (de N0 à 0.2 N0)
     on retire les plus mauvais loups.

HYPOTHÈSES :
  1. A (qui choisit la branche de la mutation) : un scalaire par loup, A = 2 a r - a (le papier ne
     précise pas s'il est par loup ou par variable).
  2. q_ini = 0.1, q_end = 0.9 (meilleur réglage de l'étude de sensibilité du papier).
  3. Les loups replacés par l'EPD sont évalués tout de suite (le budget compte ces évaluations).
  4. Taille minimale 4 (3 leaders + 1 omega) ; avec N0 = 30, la formule donne 6 à la fin.
  5. Le budget est compté en évaluations ; la dernière itération est tronquée si le budget ne
     suffit plus (on n'évalue que les premiers loups).
Bibliothèques : numpy seulement.
"""
import numpy as np


def run(func, lb, ub, dim, pop_size=30, max_evals=15000, seed=0,
        b=1.5, k_frac=0.25, q_ini=0.1, q_end=0.9, n1=0.8, n2=3.0, n_min=4):
    rng = np.random.default_rng(seed)
    N0 = pop_size
    pos = rng.uniform(lb, ub, size=(N0, dim))
    fit = np.array([func(p) for p in pos])
    nfe = N0
    best_f, best_x = fit.min(), pos[fit.argmin()].copy()
    history, size_hist = [], []

    def evaluate(X):
        nonlocal nfe
        m = min(len(X), max_evals - nfe)
        f = np.full(len(X), np.inf)
        for i in range(m):
            f[i] = func(X[i])
        nfe += m
        return f

    while nfe < max_evals:
        N = len(pos)
        frac = nfe / max_evals
        a = 2.0 * (1.0 - frac)
        B = b * frac
        order = np.argsort(fit)
        L = pos[order[:3]]
        Xs = []
        for lead in L:
            A = 2.0 * a * rng.random((N, dim)) - a
            C = 2.0 * rng.random((N, dim))
            Xs.append(lead - A * np.abs(C * lead - pos))
        Xavg = (Xs[0] + Xs[1] + Xs[2]) / 3.0
        A_s = 2.0 * a * rng.random(N) - a                       # HYPOTHÈSE 1
        rr = np.array([rng.choice(np.delete(np.arange(N), i), 2, replace=False) for i in range(N)])
        r1, r2 = rr[:, 0], rr[:, 1]                             # rand1 != rand2, tous deux != i
        explo = Xavg + rng.random((N, 1)) * (pos[r1] - pos[r2])
        exploit = Xavg + B * rng.random((N, dim)) * (L[0] - Xavg)
        new = np.where((np.abs(A_s) >= 1.0)[:, None], explo, exploit)
        pos = np.clip(new, lb, ub)
        fit = evaluate(pos)
        if fit.min() < best_f:
            best_f, best_x = fit.min(), pos[fit.argmin()].copy()
        if nfe >= max_evals:
            history.append(best_f); size_hist.append(N); break

        # --- EPD : on replace la fraction k la plus mauvaise ---
        order = np.argsort(fit)
        alpha = pos[order[0]].copy()
        n_bad = max(1, int(round(k_frac * N)))
        bad = order[N - n_bad:]
        q = q_ini + (q_end - q_ini) * nfe / max_evals
        toward = rng.random(n_bad) < q
        Xb = pos[bad]
        Xb_new = np.where(toward[:, None], Xb + (alpha - rng.random((n_bad, dim)) * Xb),
                          lb + (ub - lb) * rng.random((n_bad, dim)))
        pos[bad] = np.clip(Xb_new, lb, ub)
        fit[bad] = evaluate(pos[bad])
        if fit.min() < best_f:
            best_f, best_x = fit.min(), pos[fit.argmin()].copy()

        # --- NPSR : réduction non linéaire de la taille ---
        N_next = max(n_min, int(round(N0 * (1.0 - n1 * (nfe / max_evals) ** n2))))
        if N_next < len(pos):
            keep = np.argsort(fit)[:N_next]
            pos, fit = pos[keep], fit[keep]
        history.append(best_f); size_hist.append(len(pos))

    return {"best_x": best_x, "best_f": float(best_f), "history": history, "n_evals": nfe,
            "pop_size": size_hist}
