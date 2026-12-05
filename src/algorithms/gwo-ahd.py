"""
GWO-AHD  (Grey Wolf Optimizer + jeu Hawk-Dove Adaptatif)

Joueurs : les loups omega (tous sauf alpha, beta, delta).
Stratégies :
  - Hawk (H, exploration)  : mouvement scout,  X_i = X_r - A | C_g X_r - X_i |
                             (r = loup tiré au hasard, r != i ; A = 2a r1 - a ; C_g = 2 r2)
  - Dove (D, exploitation) : mouvement GWO standard, X_i = (X_1 + X_2 + X_3) / 3
  - alpha, beta, delta utilisent toujours le mouvement GWO standard.

Stratégie mixte : x_t = proportion de Hawks. À chaque itération, chaque omega choisit
Hawk avec la probabilité x_t (tirage de Bernoulli), sinon Dove.

Matrice de gains (V = valeur de l'exploration, K = coût du conflit, 0 < V < K) :
                 Hawk         Dove
      Hawk     (V-K)/2         V
      Dove        0           V/2
  (on note K le coût, et pas C, pour ne pas confondre avec le coefficient C de GWO)

Gains espérés :  u_H(x) = x (V-K)/2 + (1-x) V        u_D(x) = (1-x) V / 2
                 u_H - u_D = (V - K x) / 2          équilibre mixte : x* = V / K

Partie adaptative (après le déplacement et l'évaluation) :
    Delta_i = max(0, f_avant_i - f_apres_i)                 (amélioration de chaque omega)
    g_i     = Delta_i / (max_j Delta_j + eps)               (normalisation dans [0, 1])
    g_bar   = moyenne des g_i sur les omega
    G_t     = (1 - beta) G_{t-1} + beta g_bar               (moyenne mobile exponentielle)
    V_t     = clip(1 - G_t, V_min, 1)                       (peu de progrès -> V grand)
    x_{t+1} = clip(x_t + eta x_t (1 - x_t) (V_t - K x_t) / 2,  x_min, x_max)   (réplicateur)

Bibliothèques : numpy seulement.
"""
import numpy as np


# calcule la prochaine position de chaque loup (formule GWO standard, identique à gwo.py)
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


# mouvement exploratoire des Hawks (scout)
def scout_move(pos, hawks, a, rng, scout_mode="gwo"):
    """Mouvement scout pour les loups d'indices `hawks` : X_i = X_r - A | C_g X_r - X_i |.
    r est tiré au hasard dans la population, différent de i.
      scout_mode="gwo"   : A = 2a r1 - a, C_g = 2 r2, tirés par variable (description de l'approche)
      scout_mode="paper" : A dans (-2, 2), C_g = 2 r1, un seul tirage par loup (comme hawk-dove-gwo.py)
    Renvoie les nouvelles positions des Hawks (nb_hawks, D)."""
    P, D = pos.shape
    n = len(hawks)
    # r != i : on tire dans {0..P-2} puis on décale de 1 ceux qui sont >= i
    r = rng.integers(P - 1, size=n)
    r = r + (r >= hawks)
    x_r, x_i = pos[r], pos[hawks]
    if scout_mode == "gwo":
        A = 2.0 * a * rng.random((n, D)) - a    # A = 2a r1 - a   (même coefficient que GWO)
        C_g = 2.0 * rng.random((n, D))          # C_g = 2 r2
    else:
        A = rng.uniform(-2.0, 2.0, size=(n, 1)) # A_scout dans (-2, 2)
        C_g = 2.0 * rng.random((n, 1))          # 2 r1
    return x_r - A * np.abs(C_g * x_r - x_i)


# dynamique du réplicateur (une itération)
def replicator_step(x, V, K, eta, x_min, x_max):
    """x_{t+1} = clip(x + eta x (1-x) (u_H - u_D), x_min, x_max)  avec  u_H - u_D = (V - K x) / 2."""
    dU = (V - K * x) / 2.0                      # u_H(x) - u_D(x)
    return float(np.clip(x + eta * x * (1.0 - x) * dU, x_min, x_max))


def run(func, lb, ub, dim, pop_size=30, max_evals=15000, seed=0,
        K=2.0,                      # HYPOTHÈSE : coût du conflit ; K > 1 pour que x* = V/K < 1 (ici x* <= 0.5)
        eta=1.0,                    # HYPOTHÈSE : vitesse du réplicateur (voir explication : stable si eta < ~8)
        beta_ema=0.2,               # HYPOTHÈSE : lissage EMA (20 % pour la nouvelle mesure)
        V_min=0.1,                  # HYPOTHÈSE : V ne descend jamais sous V_min (l'exploration garde une valeur)
        x_min=0.05, x_max=0.95,     # HYPOTHÈSE : bornes de la proportion de Hawks
        x0=None,                    # None -> x0 = V_0 / K (on démarre à l'équilibre du jeu)
        G0=0.5,                     # HYPOTHÈSE : amélioration lissée de départ (neutre)
        eps=1e-12,                  # évite la division par 0 dans la normalisation
        scout_mode="gwo",           # "gwo" (A = 2a r1 - a) ou "paper" (A dans (-2, 2), comme GWO-HD)
        fixed_hawk=None):           # ABLATION : un nombre p -> x_t = p constant, pas d'adaptation
    """Lance GWO-AHD. `func(x)` prend un vecteur numpy et renvoie un float (à minimiser).

    Renvoie un dictionnaire :
      best_x, best_f   : meilleure solution trouvée
      history          : meilleure valeur (best-so-far) à la fin de chaque itération
      n_evals          : nombre d'évaluations de la fonction utilisées
      hawk_ratio       : x_t, probabilité de Hawk pour l'itération suivante (fin de chaque itération)
      hawk_frac        : proportion de Hawks réellement tirés parmi les omega (à chaque itération)
      V                : V_t, valeur de l'exploration (fin de chaque itération)
      G                : G_t, amélioration lissée (EMA)
      g_bar            : amélioration moyenne normalisée brute de l'itération (avant lissage)
    """
    if scout_mode not in ("gwo", "paper"):
        raise ValueError("scout_mode doit valoir 'gwo' ou 'paper'")
    if pop_size < 4:
        raise ValueError("il faut au moins 4 loups (3 leaders + 1 omega)")

    rng = np.random.default_rng(seed)

    # --- état du jeu ---
    G = float(G0)
    V = float(np.clip(1.0 - G, V_min, 1.0))
    if fixed_hawk is not None:
        x = float(fixed_hawk)                   # ablation : probabilité de Hawk fixe
    elif x0 is None:
        x = float(np.clip(V / K, x_min, x_max)) # on démarre à l'équilibre x* = V_0 / K
    else:
        x = float(x0)

    # --- initialisation : positions aléatoires dans [lb, ub] ---
    pos = rng.uniform(lb, ub, size=(pop_size, dim))
    fit = np.array([func(p) for p in pos])
    n_evals = pop_size

    best_f, best_x = fit.min(), pos[fit.argmin()].copy()
    n_iter = (max_evals - pop_size) // pop_size     # budget en évaluations -> nb d'itérations
    history, hawk_ratio, hawk_frac, V_hist, G_hist, g_hist = [], [], [], [], [], []

    for j in range(n_iter):
        a = 2.0 * (1.0 - j / n_iter)                # a décroît linéairement de 2 vers 0

        # --- leaders alpha, beta, delta : les 3 meilleurs de la population courante ---
        leader_idx = np.argsort(fit)[:3]
        leaders = pos[leader_idx]
        is_omega = np.ones(pop_size, dtype=bool)
        is_omega[leader_idx] = False
        omega = np.flatnonzero(is_omega)

        # --- jeu : chaque omega choisit Hawk avec la probabilité x_t (Bernoulli) ---
        choose_hawk = rng.random(len(omega)) < x
        hawks = omega[choose_hawk]

        # --- déplacement : GWO standard pour tout le monde (leaders + Doves) ... ---
        new_pos = gwo_move(pos, leaders, a, rng)
        # --- ... puis mouvement scout pour les Hawks ---
        if len(hawks) > 0:
            new_pos[hawks] = scout_move(pos, hawks, a, rng, scout_mode)
        new_pos = np.clip(new_pos, lb, ub)          # on reste dans les bornes

        # --- évaluation ---
        old_fit = fit                               # fitness avant déplacement (même loup i)
        pos = new_pos
        fit = np.array([func(p) for p in pos])
        n_evals += pop_size
        if fit.min() < best_f:
            best_f, best_x = fit.min(), pos[fit.argmin()].copy()

        # --- mesure de l'amélioration des omega ---
        delta = np.maximum(0.0, old_fit[omega] - fit[omega])   # Delta_i = max(0, f_avant - f_après)
        g_hat = delta / (delta.max() + eps)                    # normalisation dans [0, 1]
        g_bar = float(g_hat.mean())                            # moyenne sur les N - 3 omega

        # --- jeu adaptatif : EMA, valeur de l'exploration, réplicateur ---
        G = (1.0 - beta_ema) * G + beta_ema * g_bar            # G_t = (1-beta) G_{t-1} + beta g_bar
        V = float(np.clip(1.0 - G, V_min, 1.0))                # V_t = clip(1 - G_t, V_min, 1)
        if fixed_hawk is None:
            x = replicator_step(x, V, K, eta, x_min, x_max)    # x_{t+1}

        history.append(best_f)
        hawk_ratio.append(x)
        hawk_frac.append(float(choose_hawk.mean()))
        V_hist.append(V)
        G_hist.append(float(G))
        g_hist.append(g_bar)

    return {"best_x": best_x, "best_f": float(best_f), "history": history, "n_evals": n_evals,
            "hawk_ratio": hawk_ratio, "hawk_frac": hawk_frac, "V": V_hist, "G": G_hist,
            "g_bar": g_hist}
