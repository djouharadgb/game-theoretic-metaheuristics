"""
GWO-VPS  (GWO à population et stratégie variables, Li, Bai et Hou, Drones 9(9):613, 2025)

Le papier traite la recherche de cibles mobiles par drones : une solution est un trajet, codé de
deux façons (codage par mouvements / par positions), et une phase locale applique quatre opérateurs
de lissage de trajet. Ces deux éléments n'ont pas de sens pour une fonction de R^d, et le "variable
population" du titre désigne ce double codage (pas une taille de population qui change).
Ce que l'on garde, et qui s'applique à toute fonction continue, c'est le cœur d'optimisation :
le choix de la règle de mise à jour et du coefficient d'exploitation par Q-learning.

Règles de mise à jour (le Q-learning en choisit une par loup et par itération) :
  R1 (un seul leader, éq. 13-14) : D = |C1 X_p - X|,  X(t+1) = X_p - theta C2 D
         C1 = 2 rv,  C2 = 2 d rv - d,  d = 2 (1 - fes / FEs)      X_p = alpha (estimation de la proie)
  R2 (trois leaders pondérés, éq. 18-21) : X_wk = X_k - theta A_k |C_k X_k - X|  (k = alpha, beta, delta)
         X(t+1) = a1 X_w1 + a2 X_w2 + a3 X_w3,  a_k = 0.5 (1 - F_k / (F_alpha + F_beta + F_delta))
         A_k = 2 a r - a, a(t) = 2 exp(-2 t / T)   (Algorithme 1, ligne 5)
  theta dans {conservateur, modéré, agressif}.

HYPOTHÈSES (absentes du texte publié ou incohérentes) :
  1. Le texte dit que d décroît "linéairement de 2 à 0" mais écrit d = 1 - fes/FEs : on prend
     d = 2 (1 - fes/FEs), conforme au texte.
  2. theta in {0.5, 1.0, 1.5} (valeurs numériques non données).
  3. Q-learning standard, une Q-table partagée : état = (le meilleur loup de la population est-il
     meilleur qu'à l'itération précédente ? 0/1) ; action = (règle, theta) -> 6 actions ;
     récompense = +1 si le loup s'est amélioré par rapport à sa valeur précédente, -1 sinon ;
     Q(s,a) += lr (r + gamma max Q(s',.) - Q(s,a)) avec lr = 0.1, gamma = 0.9, epsilon = 0.1.
  4. F peut être négatif (Schwefel, sac à dos) : pour les poids a_k, on utilise F - F_min_pop + 1e-12
     (même ordre, sum a_k = 1 conservé).
  5. La phase locale (lissage de trajet, déclenchée quand sin(0.2 t) <= -0.5) n'est pas transposable :
     toutes les itérations utilisent la phase globale.
Bibliothèques : numpy seulement.
"""
import numpy as np

THETAS = (0.5, 1.0, 1.5)


def run(func, lb, ub, dim, pop_size=30, max_evals=15000, seed=0,
        lr=0.1, gamma=0.9, epsilon=0.1, thetas=THETAS):
    rng = np.random.default_rng(seed)
    N = pop_size
    n_act = 2 * len(thetas)
    Q = np.zeros((2, n_act))
    pos = rng.uniform(lb, ub, size=(N, dim))
    fit = np.array([func(p) for p in pos])
    n_evals = N
    best_f, best_x = fit.min(), pos[fit.argmin()].copy()
    T = (max_evals - N) // N
    state = 1
    prev_min = fit.min()
    history, act_hist = [], []
    for t in range(T):
        a = 2.0 * np.exp(-2.0 * t / T)
        d = 2.0 * (1.0 - n_evals / max_evals)
        order = np.argsort(fit)
        L = pos[order[:3]]; FL = fit[order[:3]]
        Fs = FL - fit.min() + 1e-12
        wts = 0.5 * (1.0 - Fs / Fs.sum())
        greedy = np.flatnonzero(Q[state] == Q[state].max())
        acts = np.where(rng.random(N) < epsilon, rng.integers(n_act, size=N), rng.choice(greedy, size=N))
        rule = acts // len(thetas)
        theta = np.asarray(thetas)[acts % len(thetas)][:, None]
        # R1 : un seul leader (alpha)
        C1 = 2.0 * rng.random((N, dim)); rv = rng.random((N, dim))
        C2 = 2.0 * d * rv - d
        new1 = L[0] - theta * C2 * np.abs(C1 * L[0] - pos)
        # R2 : trois leaders pondérés
        new2 = np.zeros_like(pos)
        for k in range(3):
            A = 2.0 * a * rng.random((N, dim)) - a
            C = 2.0 * rng.random((N, dim))
            new2 += wts[k] * (L[k] - theta * A * np.abs(C * L[k] - pos))
        new = np.where((rule == 0)[:, None], new1, new2)
        pos = np.clip(new, lb, ub)
        old_fit = fit
        fit = np.array([func(p) for p in pos])
        n_evals += N
        if fit.min() < best_f:
            best_f, best_x = fit.min(), pos[fit.argmin()].copy()
        new_state = int(fit.min() < prev_min)
        prev_min = fit.min()
        reward = np.where(fit < old_fit, 1.0, -1.0)
        for i in range(N):                                   # mise à jour de la Q-table
            Q[state, acts[i]] += lr * (reward[i] + gamma * Q[new_state].max() - Q[state, acts[i]])
        state = new_state
        history.append(best_f)
        act_hist.append(np.bincount(acts, minlength=n_act) / N)
    return {"best_x": best_x, "best_f": float(best_f), "history": history, "n_evals": n_evals,
            "actions": np.array(act_hist)}
