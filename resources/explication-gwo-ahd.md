# GWO-AHD : Grey Wolf Optimizer avec jeu Hawk-Dove adaptatif

Code : `gwo-ahd.py` (à placer dans `src/algorithms/`). Même interface que `gwo.py` et `hawk-dove-gwo.py`.

---

## 1. Le problème

GWO règle l'équilibre exploration / exploitation avec un seul paramètre, `a(t)`, qui décroît de 2 à 0 **selon un calendrier fixé à l'avance**. Au début `|A|` peut dépasser 1 (exploration), à la fin `|A| < 1` (exploitation).

Limite : la décroissance ne tient pas compte de l'état de la recherche. Si les loups sont bloqués dans une mauvaise vallée, GWO réduit quand même l'exploration. C'est la cause de la **convergence prématurée**.

Objectif : que l'algorithme puisse dire « je progresse, je continue d'exploiter ; je ne progresse plus, j'explore de nouveau ».

## 2. Le jeu

| Jeu Hawk-Dove | Interprétation dans GWO |
|---|---|
| Joueurs | les loups omega (N − 3) |
| Hawk (H) | exploration : mouvement scout |
| Dove (D) | exploitation : mouvement GWO standard |
| Ressource V | valeur de l'exploration (amélioration possible) |
| Coût du conflit K | coût d'une exploration excessive |
| Proportion de Hawks x | part des omega qui explorent |

Alpha, beta et delta ne jouent pas : ils gardent leur rôle de guides et se déplacent toujours avec la formule GWO standard.

**Notation.** Le coût du conflit est noté **K** et non C, pour ne pas le confondre avec le coefficient `C = 2 r2` de GWO.

### 2.1 Les deux mouvements

- **Dove (GWO standard)** : pour chaque leader p ∈ {α, β, δ}
  `A = 2a r1 − a`, `C = 2 r2`, `D = |C X_p − X_i|`, `X_k = X_p − A D`, puis `X_i(t+1) = (X_1 + X_2 + X_3) / 3`.
- **Hawk (scout, papier [7])** : `X_i(t+1) = X_r − A |C_g X_r − X_i|`, où r est un loup tiré au hasard (r ≠ i), `A = 2a r1 − a`, `C_g = 2 r2`.
  Le loup ne suit plus les leaders mais un loup quelconque : nouvelles directions, diversité préservée.

### 2.2 Matrice de gains (0 < V < K)

|        | Hawk | Dove |
|---|---|---|
| **Hawk** | (V − K)/2 | V |
| **Dove** | 0 | V/2 |

- H contre H : trop d'explorateurs, effort gaspillé, gain négatif.
- H contre D : l'explorateur peut découvrir ce que l'exploitant n'a pas trouvé, il prend V.
- D contre D : les deux exploitent l'information existante et se partagent V.

### 2.3 Gains espérés et équilibre

Avec x = proportion de Hawks :

- `u_H(x) = x (V − K)/2 + (1 − x) V`
- `u_D(x) = (1 − x) V / 2`
- `u_H − u_D = (V − K x) / 2`

À l'équilibre, `u_H = u_D`, donc **x\* = V / K** (équilibre de Nash mixte, et stratégie évolutionnairement stable du Hawk-Dove).

## 3. La dynamique du réplicateur

La proportion de Hawks évolue vers la stratégie qui rapporte le plus :

`x_{t+1} = clip( x_t + η x_t (1 − x_t) (V_t − K x_t) / 2 ,  x_min , x_max )`

- `u_H > u_D` (x < x\*) : x augmente, plus de loups explorent.
- `u_H < u_D` (x > x\*) : x diminue, plus de loups exploitent.
- `u_H = u_D` : x ne bouge plus.

Les bornes `x_min`, `x_max` empêchent la population de devenir 100 % Hawk ou 100 % Dove.

## 4. La contribution : V devient adaptatif

Dans le Hawk-Dove classique (et dans [7]), V est fixe, donc l'équilibre x\* aussi. Ici V dépend des progrès réels de la recherche (minimisation) :

1. **Amélioration de chaque omega** : `Δ_i = max(0, f(X_i(t)) − f(X_i(t+1)))`
2. **Normalisation** : `ĝ_i = Δ_i / (max_j Δ_j + ε)`, dans [0, 1], indépendante de l'échelle de f.
3. **Moyenne** : `ḡ_t = (1/N_ω) Σ ĝ_i`
4. **Lissage (EMA)** : `G_t = (1 − β) G_{t−1} + β ḡ_t`
5. **Valeur de l'exploration** : `V_t = clip(1 − G_t, V_min, 1)`

Lecture : beaucoup de progrès → G grand → V petit → x\* = V/K petit → moins de Hawks (on exploite). Stagnation → G petit → V grand → x\* grand → plus de Hawks (on explore de nouveau).

Remarque honnête : à cause de la normalisation par le max, ḡ mesure surtout **à quel point l'amélioration est répandue** dans la population (combien de loups progressent, et de combien par rapport au meilleur), pas sa taille absolue. Si aucun loup ne progresse, tous les ĝ_i valent 0, G baisse et V monte : c'est exactement le signal de stagnation voulu.

## 5. Pseudo-code

```
initialiser N loups au hasard dans [lb, ub], évaluer f
G ← G0 ;  V ← clip(1 − G, V_min, 1) ;  x ← V / K
pour t = 0 .. T−1 :
    a ← 2 (1 − t/T)
    α, β, δ ← 3 meilleurs loups ;  Ω ← les N − 3 autres
    pour chaque i dans Ω : Hawk avec probabilité x, sinon Dove
    leaders et Doves : mouvement GWO standard
    Hawks           : mouvement scout  X_r − A |C_g X_r − X_i|
    clip dans [lb, ub], évaluer f
    Δ_i ← max(0, f_avant_i − f_après_i)   pour i dans Ω
    ĝ_i ← Δ_i / (max Δ + ε) ;  ḡ ← moyenne(ĝ)
    G ← (1 − β) G + β ḡ
    V ← clip(1 − G, V_min, 1)
    x ← clip(x + η x (1 − x) (V − K x) / 2, x_min, x_max)
    enregistrer best_f, x, V, G
```

## 6. Différences avec GWO-HD (papier [7])

| Aspect | GWO-HD [7] | GWO-AHD (notre approche) |
|---|---|---|
| Jeu | Hawk-Dove | Hawk-Dove |
| Stratégies | Hawk = alpha_noise ou scout, Dove = GWO | Hawk = scout, Dove = GWO |
| Joueurs | loups voisins (distance < n0) | loups omega, au niveau de la population |
| Type d'un loup | type mémorisé, copié chez un voisin mieux noté | tiré à chaque itération avec la probabilité x_t |
| Mise à jour des types | imitation locale (l0 voisins) | dynamique du réplicateur sur x |
| Paramètres du jeu | V = 40, C = 70 fixes | V_t adaptatif, K fixe |
| Retour de la recherche | aucun : les gains ne dépendent que des types | V_t calculé à partir des améliorations réelles |

À vérifier avant d'écrire « nouveau » dans le rapport : dans [7], le jeu ne regarde pas la qualité des solutions, il ne compte que les rencontres Hawk/Dove entre voisins (c'est ce qu'on a codé dans `hawk-dove-gwo.py`). La boucle de rétroaction « amélioration → V → x » est donc bien ce qui distingue notre approche.

## 7. Paramètres et choix par défaut

| Paramètre | Défaut | Justification |
|---|---|---|
| `K` | 2.0 | Il faut **K > 1** : comme V ≤ 1, x\* = V/K ≤ 1/K. Avec K = 2, x\* ∈ [V_min/2, 0.5] = [0.05, 0.5] : jamais plus de la moitié des omega en exploration. Avec K ≤ 1, x\* pourrait atteindre 1 (tout le monde explore) et la condition V < K du Hawk-Dove ne serait plus garantie. |
| `eta` | 1.0 | Près de l'équilibre, l'écart x − x\* est multiplié à chaque itération par `1 − η K x*(1 − x*)/2`. Avec K = 2 et x\* ≈ 0.4 : facteur ≈ 1 − 0.24 η. Pour η = 1, x rattrape x\* en 4 à 5 itérations (sur environ 500), donc la dynamique suit bien V sans être instantanée. Au-delà de η ≈ 4 x oscille, au-delà de η ≈ 8 la dynamique devient instable. η = 1 suffit donc ; η = 2 ou 3 rendrait le jeu plus réactif. |
| `beta_ema` | 0.2 | La nouvelle mesure compte pour 20 % : mémoire d'environ 5 itérations, cohérente avec la vitesse de x. |
| `V_min` | 0.1 | L'exploration garde toujours un peu de valeur (x\* ≥ 0.05). |
| `x_min`, `x_max` | 0.05, 0.95 | Jamais 0 % ni 100 % de Hawks. Avec K = 2, `x_max` ne sert pas en pratique (x\* ≤ 0.5). |
| `G0` | 0.5 | Départ neutre : V_0 = 0.5. |
| `x0` | None | None → x_0 = V_0 / K = 0.25 : on démarre à l'équilibre du jeu. |
| `scout_mode` | "gwo" | "gwo" : `A = 2a r1 − a`, comme dans la description de l'approche. "paper" : A ∈ (−2, 2) constant, comme le scout de `hawk-dove-gwo.py`. |
| `fixed_hawk` | None | Un nombre p → x_t = p à chaque itération, pas d'adaptation (version ablation). |

Point à discuter : en mode `"gwo"`, le coefficient A du scout décroît avec `a(t)`. En fin de recherche (a → 0), un Hawk saute presque sur la position du loup r : il explore encore entre les loups, mais avec de petits pas. En mode `"paper"`, le pas reste grand jusqu'à la fin. Les deux modes sont disponibles pour comparer.

## 8. Valeurs renvoyées par `run()`

`best_x`, `best_f`, `history`, `n_evals` (comme `gwo.py`), plus les courbes du jeu :

- `hawk_ratio` : x_t après chaque itération (probabilité de Hawk pour l'itération suivante) ;
- `hawk_frac` : proportion de Hawks réellement tirés parmi les omega ;
- `V`, `G`, `g_bar` : valeur de l'exploration, amélioration lissée, amélioration brute.

Utilisation (le nom contient un tiret, on le charge par son chemin, comme dans le notebook GWO-HD) :

```python
spec = importlib.util.spec_from_file_location("gwo_ahd", algo_dir / "gwo-ahd.py")
ahd = importlib.util.module_from_spec(spec); spec.loader.exec_module(ahd)
r = ahd.run(prob, prob.lb, prob.ub, prob.dim, pop_size=30, max_evals=15000, seed=0)
r_fixe = ahd.run(prob, prob.lb, prob.ub, prob.dim, seed=0, fixed_hawk=0.25)   # ablation
```

**Fonctions dynamiques** : l'algorithme réévalue toute la population à chaque itération, donc il fonctionne sans modification avec `prob.reset()` et l'erreur hors ligne. Attention seulement : quand l'environnement change, `f_avant` a été mesuré dans l'ancien environnement, donc Δ_i peut être faussé pendant une itération. L'EMA amortit cet effet.

## 9. Expériences prévues

| Algorithme | Rôle |
|---|---|
| GWO standard | référence |
| GWO-HD [7] (scout) | comparaison avec le papier |
| GWO + Hawk fixe (`fixed_hawk=p`) | montrer que c'est l'**adaptation** qui aide, pas seulement l'ajout de mouvements scout |
| GWO-AHD | notre approche |

Pour l'ablation, prendre p = 0.25 (valeur de départ de GWO-AHD) et, si possible, p = moyenne de `hawk_ratio` observée dans GWO-AHD : ainsi les deux versions font en moyenne autant d'exploration, et la seule différence est le moment où elle a lieu.

Fonctions : Rastrigin, Rosenbrock, Schwefel (+ versions décalées et tournées, et fonctions dynamiques du projet) ; 0/1 Knapsack plus tard (version binaire à écrire).

Protocole : 30 runs indépendants, mêmes graines et même budget pour tous ; meilleure valeur, moyenne, écart-type, courbes de convergence, temps de calcul, test de Wilcoxon. Pour GWO-AHD, tracer aussi **x_t** et **V_t** : c'est la preuve que le jeu s'adapte pendant la recherche.

## 10. Points à justifier devant l'encadrante

1. La matrice de gains est une **hypothèse de modélisation** : il faut défendre pourquoi trop d'exploration est un coût (H contre H négatif).
2. `V_min > 0` et les bornes sur x sont nécessaires pour ne jamais supprimer complètement une stratégie.
3. K > 1 est nécessaire pour avoir un équilibre intérieur avec V ∈ [V_min, 1].
4. Un jeu adaptatif ne garantit pas un meilleur résultat : seule la comparaison avec la version à probabilité fixe peut montrer que l'adaptation est utile.
