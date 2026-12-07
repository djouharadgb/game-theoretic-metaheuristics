"""
ECFA-HD-GWO : l'algorithme de fourragement coordonné de Liu et Wang (IITA 2008) transposé au GWO.

Le papier d'origine n'est PAS une métaheuristique d'optimisation : des agents se partagent des
ressources, et la population doit atteindre l'ESS du jeu Hawk-Dove (x* = V / C) grâce à la dynamique
du réplicateur, complétée par trois éléments : introspection, imitation et facteur d'accélération.
On ne peut donc pas le lancer tel quel sur une fonction objectif.

Transposition retenue (la plus fidèle possible) : on garde SON mécanisme de coordination et on
remplace le fourragement par le déplacement des loups.
  - Chaque loup omega a un type Hawk ou Dove (comme GWO-HD). Hawk -> mouvement exploratoire
    (alpha_noise par défaut, comme GWO-AHD v3 ; "scout" possible), Dove -> GWO standard.
    alpha, beta, delta : toujours GWO standard.
  - Gains = ceux de l'environnement (matrice Hawk-Dove avec V et C FIXES, comme dans le papier) :
    ils ne dépendent pas de la progression de la recherche. C'est la différence essentielle avec
    GWO-AHD (V_t lié à la stagnation).
  - Après chaque itération, chaque loup révise sa stratégie :
      introspection (proba p_intro) : il compare le gain espéré de sa stratégie et de l'autre contre
          la population actuelle, u_H(x) = x (V-C)/2 + (1-x) V, u_D(x) = (1-x) V/2 ; si l'autre est
          meilleure, il change avec la proba lam * (u_autre - u_sienne) / Delta ;
      imitation (sinon) : chaque loup joue une partie contre un adversaire tiré au hasard ; il compare
          son gain à celui d'un modèle k tiré au hasard et copie le type de k avec la proba
          lam * (gain_k - gain_i) / Delta si gain_k > gain_i
          (imitation proportionnelle : en moyenne, c'est la dynamique du réplicateur) ;
      lam = facteur d'accélération (lam > 1 : convergence plus rapide vers l'ESS).
    Delta = écart maximal entre deux gains de la matrice (normalisation pour avoir une proba).
La proportion de Hawks converge donc vers l'ESS V / C, quelle que soit l'état de la recherche.

HYPOTHÈSES (le texte intégral du papier n'est pas accessible en ligne ; seules les idées
introspection / imitation / accélération sont décrites dans le résumé) :
  1. Règles de révision ci-dessus (forme standard de l'introspection et de l'imitation proportionnelle).
  2. p_intro = 0.5, lam = 2.0.
  3. V = 40, C = 70 (valeurs de GWO-HD, ESS = 0.571), proportion initiale de Hawks 0.3,
     bruit alpha_noise sigma = 0.1 (ub - lb) : mêmes valeurs que GWO-HD / GWO-AHD v3.
Bibliothèques : numpy seulement.
"""
import numpy as np

HAWK, DOVE = 1, 0


def _payoff(ti, tk, V, C):
    """Gain du joueur de type ti contre tk (vectorisé)."""
    return np.where(ti == HAWK, np.where(tk == HAWK, (V - C) / 2.0, V),
                    np.where(tk == HAWK, 0.0, V / 2.0))


def run(func, lb, ub, dim, pop_size=30, max_evals=15000, seed=0,
        V=40.0, C=70.0, hawk_ratio0=0.3, lam=2.0, p_intro=0.5,
        hawk_move="alpha_noise", noise_scale=0.1):
    if hawk_move not in ("alpha_noise", "scout"):
        raise ValueError("hawk_move doit valoir 'alpha_noise' ou 'scout'")
    rng = np.random.default_rng(seed)
    N = pop_size
    Delta = V - (V - C) / 2.0                     # plus grand écart possible entre deux gains
    pos = rng.uniform(lb, ub, size=(N, dim))
    fit = np.array([func(p) for p in pos])
    n_evals = N
    types = np.where(rng.random(N) < hawk_ratio0, HAWK, DOVE)
    best_f, best_x = fit.min(), pos[fit.argmin()].copy()
    n_iter = (max_evals - N) // N
    history, hawk_ratio, hawk_frac = [], [], []

    for j in range(n_iter):
        a = 2.0 * (1.0 - j / n_iter)
        leader_idx = np.argsort(fit)[:3]
        leaders = pos[leader_idx]
        omega = np.ones(N, bool); omega[leader_idx] = False
        hawks = np.flatnonzero(omega & (types == HAWK))

        cand = []
        for lead in leaders:
            A = 2.0 * a * rng.random((N, dim)) - a
            Cg = 2.0 * rng.random((N, dim))
            cand.append(lead - A * np.abs(Cg * lead - pos))
        new = (cand[0] + cand[1] + cand[2]) / 3.0
        if len(hawks):
            if hawk_move == "alpha_noise":
                new[hawks] = cand[0][hawks] + rng.normal(0.0, noise_scale * (ub - lb), (len(hawks), dim))
            else:
                r = rng.integers(N - 1, size=len(hawks)); r = r + (r >= hawks)
                As = rng.uniform(-2.0, 2.0, (len(hawks), 1)); r1 = rng.random((len(hawks), 1))
                new[hawks] = pos[r] - As * np.abs(2.0 * r1 * pos[r] - pos[hawks])
        pos = np.clip(new, lb, ub)
        fit = np.array([func(p) for p in pos])
        n_evals += N
        if fit.min() < best_f:
            best_f, best_x = fit.min(), pos[fit.argmin()].copy()
        hawk_frac.append(float(np.mean(types[omega] == HAWK)))

        # --- révision des stratégies (ECFA : introspection / imitation / accélération) ---
        x = types.mean()
        uH = x * (V - C) / 2.0 + (1.0 - x) * V
        uD = (1.0 - x) * V / 2.0
        intro = rng.random(N) < p_intro
        new_types = types.copy()
        # introspection
        gain_switch = np.where(types == HAWK, uD - uH, uH - uD)
        p_sw = np.clip(lam * gain_switch / Delta, 0.0, 1.0)
        sw = intro & (rng.random(N) < p_sw)
        new_types[sw] = 1 - types[sw]
        # imitation : chaque loup joue une partie contre un adversaire tiré au hasard (gain g),
        # puis compare son gain à celui d'un modèle k tiré au hasard (imitation proportionnelle)
        opp = rng.integers(N - 1, size=N); opp = opp + (opp >= np.arange(N))
        g = _payoff(types, types[opp], V, C)
        k = rng.integers(N - 1, size=N); k = k + (k >= np.arange(N))
        p_im = np.clip(lam * (g[k] - g) / Delta, 0.0, 1.0)
        im = (~intro) & (rng.random(N) < p_im)
        new_types[im] = types[k][im]
        types = new_types

        history.append(best_f)
        hawk_ratio.append(float(types.mean()))

    return {"best_x": best_x, "best_f": float(best_f), "history": history, "n_evals": n_evals,
            "hawk_ratio": hawk_ratio, "hawk_frac": hawk_frac}
