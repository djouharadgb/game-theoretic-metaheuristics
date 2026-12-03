"""
Papier 1 : GWO-HD  (Grey Wolf Optimizer + jeu Hawk-Dove)
Dras & Pilszczek, "Hawk-Dove Dynamics in Continuous Spaces: Escaping Local Optima
via Game-Theoretic Swarm Regulation", IVUS 2026 (CEUR-WS), section 2.3.

Idée du papier
--------------
Chaque loup a un TYPE : Hawk (H, explorateur) ou Dove (D, exploitant).
  - Les loups omega de type D se déplacent avec la formule GWO standard.
  - Les loups omega de type H se déplacent avec une règle exploratoire :
        variante "alpha_noise" :  x_i = X_alpha,i + xi          (xi = bruit aléatoire)
        variante "scout"       :  x_i = x_r - A_scout * D_scout (r = loup choisi au hasard)
          avec D_scout = | 2 r1 x_r - x_i |,  A_scout dans (-2, 2),  r1 dans (0, 1)
  - alpha, beta, delta (les 3 leaders) utilisent toujours la formule GWO standard.
Après CHAQUE itération, on joue un jeu Hawk-Dove entre voisins proches ; chaque loup
copie le type des voisins qui ont un meilleur score. Il n'y a donc PAS d'équation du
réplicateur ici : la proportion de Hawks évolue par imitation locale.

Matrice de gains (V = valeur du gain, C = coût du conflit, 0 < V < C) :
                 Hawk              Dove
      Hawk   ((V-C)/2,(V-C)/2)    (V, 0)
      Dove       (0, V)          (V/2, V/2)

Ce que le papier NE précise PAS (choix faits ici, marqués  # HYPOTHÈSE) :
  - la valeur initiale r_H(0) de la proportion de Hawks ;
  - la loi du bruit xi (variante alpha_noise) ;
  - la décroissance du paramètre a du GWO (on prend le GWO standard : 2 -> 0) ;
  - comment gérer plusieurs voisins "gagnants" (on traite les paires dans l'ordre tiré) ;
  - le rayon de voisinage pour D > 2 (le papier donne n0 = a^2/100 pour 2 variables).

Bibliothèques : numpy seulement.
Standard GWO = cas particulier : hawk_ratio0 = 0 (personne n'est jamais Hawk, car
l'imitation ne crée pas de Hawk à partir de rien).
"""
import numpy as np

# Matrice de gains : PAYOFF[type_i][type_k] = (gain de i, gain de k) ; 0 = Dove, 1 = Hawk
HAWK, DOVE = 1, 0


def payoff_table(V, C):
    """Table des gains du jeu Hawk-Dove, indexée [type_i, type_k] -> (gain_i, gain_k)."""
    t = np.zeros((2, 2, 2))
    t[HAWK, HAWK] = ((V - C) / 2, (V - C) / 2)
    t[HAWK, DOVE] = (V, 0.0)
    t[DOVE, HAWK] = (0.0, V)
    t[DOVE, DOVE] = (V / 2, V / 2)
    return t


def gwo_candidates(x, leaders, a, rng):
    """Formule GWO standard : moyenne des 3 positions X1, X2, X3 guidées par alpha, beta, delta.
    x : (P, D) positions ; leaders : (3, D) ; renvoie (X_moyenne, X_alpha_candidat)."""
    P, D = x.shape
    cand = []
    for lead in leaders:                       # alpha, beta, delta
        A = 2.0 * a * rng.random((P, D)) - a   # A = 2a r1 - a
        C = 2.0 * rng.random((P, D))           # C = 2 r2
        Dist = np.abs(C * lead - x)            # D = |C X_p - X_i|
        cand.append(lead - A * Dist)           # X_k = X_p - A D
    return (cand[0] + cand[1] + cand[2]) / 3.0, cand[0]


def hawk_dove_game(pos, types, scores_table, n0, l0, rng):
    """Jeu Hawk-Dove local, joué après chaque itération. Renvoie les nouveaux types.
    1) chaque paire de voisins (distance < n0) joue UNE fois ; les gains s'additionnent
       dans le score S_i de chacun ;
    2) chaque loup i tire au plus l0 voisins au hasard ; pour chacun, si S_i <= S_k il
       adopte le type qu'avait k (sinon il garde le sien)."""
    P = len(pos)
    diff = pos[:, None, :] - pos[None, :, :]
    dist = np.sqrt((diff ** 2).sum(axis=2))
    neigh = dist < n0
    np.fill_diagonal(neigh, False)             # pas de jeu contre soi-même

    # scores : somme des gains contre tous les voisins (chaque paire jouée une fois)
    gain_i = scores_table[types[:, None], types[None, :], 0]   # gain de i contre k
    S = (gain_i * neigh).sum(axis=1)

    new_types = types.copy()
    for i in range(P):
        voisins = np.flatnonzero(neigh[i])
        if voisins.size == 0:
            continue
        k_tires = rng.choice(voisins, size=min(l0, voisins.size), replace=False)
        for k in k_tires:
            if S[i] <= S[k]:                   # le voisin a gagné (ou égalité) : on le copie
                new_types[i] = types[k]        # HYPOTHÈSE : on copie le type de l'itération précédente
    return new_types


def run(func, lb, ub, dim, pop_size=30, max_evals=15000, seed=0,
        variant="scout",            # "scout" ou "alpha_noise"
        V=40.0, C=70.0,             # gains du jeu (valeurs du papier)
        l0=5,                       # nb max de voisins imités par loup et par itération (papier)
        n0=None,                    # rayon de voisinage ; None -> a^2/100 comme dans le papier
        hawk_ratio0=0.3,            # HYPOTHÈSE : r_H(0), non donné par le papier
        noise_scale=0.1):           # HYPOTHÈSE : écart-type du bruit = noise_scale * (ub - lb)
    """Lance GWO-HD. `func(x)` prend un vecteur numpy et renvoie un float (à minimiser).

    Renvoie un dictionnaire :
      best_x, best_f   : meilleure solution trouvée
      history          : meilleure valeur (best-so-far) à la fin de chaque itération
      hawk_ratio       : proportion de Hawks à la fin de chaque itération
      n_evals          : nombre d'évaluations de la fonction utilisées
    """
    if variant not in ("scout", "alpha_noise"):
        raise ValueError("variant doit valoir 'scout' ou 'alpha_noise'")
    rng = np.random.default_rng(seed)
    if n0 is None:
        a_dom = max(abs(lb), abs(ub))
        n0 = a_dom ** 2 / 100.0                # papier : n0([-a,a]^2) = a^2 / 100
    table = payoff_table(V, C)

    # --- initialisation ---
    pos = rng.uniform(lb, ub, size=(pop_size, dim))
    fit = np.array([func(p) for p in pos])
    n_evals = pop_size
    types = np.where(rng.random(pop_size) < hawk_ratio0, HAWK, DOVE)

    best_f, best_x = fit.min(), pos[fit.argmin()].copy()
    n_iter = (max_evals - pop_size) // pop_size
    history, hawk_ratio = [], []

    for j in range(n_iter):
        a = 2.0 * (1.0 - j / n_iter)           # HYPOTHÈSE : décroissance linéaire standard du GWO

        # --- leaders alpha, beta, delta : les 3 meilleurs de la population courante ---
        order = np.argsort(fit)
        leader_idx = order[:3]
        leaders = pos[leader_idx]
        is_omega = np.ones(pop_size, dtype=bool)
        is_omega[leader_idx] = False

        # --- mouvement standard GWO pour tout le monde (sert aux Doves et aux leaders) ---
        new_pos, x_alpha_cand = gwo_candidates(pos, leaders, a, rng)

        # --- mouvement exploratoire pour les omega de type Hawk ---
        hawks = np.flatnonzero(is_omega & (types == HAWK))
        for i in hawks:
            if variant == "alpha_noise":
                # x_i = X_alpha,i + xi
                xi = rng.normal(0.0, noise_scale * (ub - lb), size=dim)
                new_pos[i] = x_alpha_cand[i] + xi
            else:
                # x_i = x_r - A_scout * | 2 r1 x_r - x_i |
                r = rng.integers(pop_size)
                A_scout = rng.uniform(-2.0, 2.0)
                r1 = rng.random()
                new_pos[i] = pos[r] - A_scout * np.abs(2.0 * r1 * pos[r] - pos[i])

        new_pos = np.clip(new_pos, lb, ub)

        # --- évaluation ---
        pos = new_pos
        fit = np.array([func(p) for p in pos])
        n_evals += pop_size
        if fit.min() < best_f:
            best_f, best_x = fit.min(), pos[fit.argmin()].copy()

        # --- jeu Hawk-Dove : mise à jour des types ---
        types = hawk_dove_game(pos, types, table, n0, l0, rng)

        history.append(best_f)
        hawk_ratio.append(float(np.mean(types == HAWK)))

    return {"best_x": best_x, "best_f": float(best_f), "history": history,
            "hawk_ratio": hawk_ratio, "n_evals": n_evals}