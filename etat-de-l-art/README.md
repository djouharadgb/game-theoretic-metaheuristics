# Comparaison de GWO-AHD avec les approches de l'état de l'art

Ce dossier ajoute au banc d'essai toutes les approches du chapitre 2 qui n'avaient pas encore été testées.
GWO-HD (scout et alpha-noise) l'était déjà. Le protocole est celui du rapport :
N = 30, 15 000 évaluations, graines 0 à 29, fonctions continues en d = 10 et d = 30 (6 statiques + 5 dynamiques),
sac à dos 0/1 (4 instances, réparation et pénalité), test de Wilcoxon (somme des rangs, bilatéral, 5 %).
Le code utilise Python 3.8+ et NumPy uniquement.

Les lignes de référence (GWO, HD-scout, HD-alpha-noise, v2, v3) ont été relancées avec ce script.
Elles redonnent **exactement** les médianes des tableaux du rapport (par exemple v3 = 9,52 sur
`shifted_rot_rastrigin` en d = 10, et v2 = 0,117 sur `knap100_uncor_rep`). Les nouvelles colonnes sont
donc directement comparables aux anciennes.

## Contenu

| Fichier | Approche (référence du rapport) | Ce qui est testé |
|---|---|---|
| `algorithms/eggo.py` | EGGO, Wang et al. 2025 | algorithme complet : GGO + jeu évolutionnaire à 3 stratégies (réplicateur), regroupement dynamique, mutation, recherche locale |
| `algorithms/ecfa-hd-gwo.py` | Fourragement Hawk-Dove, Liu et Wang 2008 | transposition : leur coordination (introspection, imitation, facteur d'accélération, gains fixes de l'environnement), appliquée aux loups Hawk/Dove du GWO |
| `algorithms/igwo.py` | kSV-IGWO, Afreen et al. 2025 | l'optimiseur IGWO (chasse DLH, Nadimi-Shahraki et al. 2021) seulement |
| `algorithms/ggwo.py` | Grouped GWO, Yang et al. 2017 | groupe de chasse (GWO) et groupe d'éclaireurs de taille fixe |
| `algorithms/gwo-vps.py` | GWO-VPS, Li et al. 2025 | le cœur d'optimisation : choix de la règle de mise à jour et du coefficient θ par Q-learning, leaders pondérés, a(t) = 2e^(-2t/T) |
| `algorithms/gwo-epd.py` | Zhang et al. 2025 | algorithme complet : opérateur de mutation, EPD, réduction non linéaire de la population |
| `algorithms/gwo.py` | GWO | le `gwo.py` d'origine n'était pas dans le dossier ; il est reconstruit et redonne exactement les résultats GWO du rapport |
| `scripts/exp_etat_art.py` | | même `call`/`un_run` que `rapport/scripts/exp.py`, avec les 6 nouveaux algorithmes |
| `scripts/main_etat_art.py` | | `python main_etat_art.py d10` (ou `d30`, ou `knap`) |
| `scripts/gen_etat_art.py` | | tableaux LaTeX et Markdown dans `tables/` |
| `tables/` | | `etat_art_medianes_{d10,d30,knap}.tex`, `etat_art_bilan.tex` (V/E/D), `etat_art_rangs.tex`, `etat_art_resultats.md` |

Chaque fichier d'algorithme a la même interface que les autres :
`run(func, lb, ub, dim, pop_size=30, max_evals=15000, seed=0)`. Les équations utilisées et toutes les
**HYPOTHÈSES** (ce que le papier ne précise pas) sont écrites en tête de chaque fichier.

## Lancer

Même arborescence que `rapport/scripts/exp.py` (chemins écrits en dur, comme dans ce fichier) :

```
/home/user/work/src/functions/      <- functions/src/functions
/home/user/work/src/algorithms/     <- gwo.py, hawk-dove-gwo.py, gwo-ahd*.py + les fichiers de algorithms/
/home/user/scripts/                 <- rapport/scripts/exp.py + les fichiers de scripts/
cd /home/user/scripts
python main_etat_art.py knap ; python main_etat_art.py d10 ; python main_etat_art.py d30
python gen_etat_art.py
```

Avec 4 cœurs, il faut environ 4 minutes pour `knap`, 3 minutes pour `d10` et 3,5 minutes pour `d30`.

## Ce qui ne peut pas être comparé directement

* **Liu et Wang 2008** n'est pas un optimiseur. Des agents se partagent des ressources, et le but est
  d'atteindre l'ESS du jeu Hawk-Dove. Le texte intégral n'est pas accessible en ligne : seuls les trois
  mécanismes (introspection, imitation, facteur d'accélération) sont connus. On les a codés sous leur forme
  standard. Une fois transposé, l'algorithme est un GWO Hawk/Dove dont la proportion de Hawks converge vers
  V/C = 0,57, **quel que soit l'état de la recherche**. C'est exactement ce qui le distingue de GWO-AHD.
* **kSV-IGWO** est une méthode de sélection de gènes : présélection par valeur de Shapley, puis IGWO,
  puis SVM. Sur nos fonctions de test, il n'y a ni caractéristiques, ni données, ni classifieur, et le
  jeu de Shapley n'agit jamais pendant la recherche. Seul l'optimiseur IGWO est donc testé.
* **GWO-VPS** optimise des trajets de drones. Le double codage du trajet (le « variable population ») et
  les quatre opérateurs de lissage de trajet n'ont pas de sens pour une fonction de R^d. Seul le choix des
  règles par Q-learning est testé. Le papier ne donne ni l'état, ni la récompense, ni les valeurs de θ et
  de ε : ce sont des hypothèses.
* **Grouped GWO** : le texte intégral (ScienceDirect, payant) n'a pas pu être lu. La version codée est une
  reconstruction à partir de la description publique (deux groupes de taille fixe). Le mouvement des
  éclaireurs est le mouvement scout de GWO-HD, et la proportion d'éclaireurs vaut 0,3. Il faut la
  présenter comme telle.
* **EGGO** : l'équation 13 contient un terme D qui n'est pas défini, et la mutation et la recherche locale
  ne sont pas chiffrées. Les choix faits sont dans le fichier. Attention : les équations 8 et 10 de GGO
  attirent les positions vers l'origine. Le très bon résultat d'EGGO sur `sphere` (1e-147) vient de ce
  biais, pas d'une meilleure recherche : il disparaît sur les fonctions décalées.
* **IGWO et GWO-EPD** gardent des solutions par sélection gloutonne ou élitiste. En dynamique, ils
  conservent donc des valeurs f(x) périmées. C'est le comportement des algorithmes publiés, qui ont été
  conçus pour le statique.

Le budget est le même pour tous : 15 000 évaluations. IGWO coûte 2N évaluations par itération, et GWO-EPD
a une population qui diminue de 30 à 6. Ils font donc un nombre d'itérations différent pour le même nombre
d'évaluations.

## Résultats (30 runs ; référence : v3 en continu, v2 sur le sac à dos, comme dans le rapport)

Bilan V/E/D de GWO-AHD contre chaque approche (+ = GWO-AHD significativement meilleur) :

| Famille | Réf. | GWO | HD-scout | HD-αnoise | EGGO | ECFA-HD | IGWO | GGWO | GWO-VPS | GWO-EPD |
|---|---|---|---|---|---|---|---|---|---|---|
| Statiques d=10 | v3 | 4/0/2 | 4/0/2 | 3/2/1 | 2/1/3 | 3/3/0 | 2/1/3 | 2/1/3 | 4/0/2 | 2/2/2 |
| Dynamiques d=10 | v3 | 4/0/1 | 5/0/0 | 2/3/0 | 2/1/2 | 3/2/0 | 3/0/2 | 4/1/0 | 3/0/2 | 3/0/2 |
| Statiques d=30 | v3 | 4/0/2 | 4/0/2 | 3/1/2 | 2/1/3 | 4/1/1 | 4/0/2 | 2/0/4 | 5/0/1 | 4/1/1 |
| Dynamiques d=30 | v3 | 5/0/0 | 5/0/0 | 3/2/0 | 3/0/2 | 4/1/0 | 3/0/2 | 3/2/0 | 4/0/1 | 3/0/2 |
| Sac à dos, réparation | v2 | 4/0/0 | 0/4/0 | 4/0/0 | 2/2/0 | 4/0/0 | 4/0/0 | 0/4/0 | 4/0/0 | 0/4/0 |
| Sac à dos, pénalité | v2 | 2/2/0 | 1/3/0 | 2/2/0 | 1/1/2 | 1/1/2 | 0/0/4 | 2/2/0 | 2/2/0 | 0/0/4 |

Rang moyen selon la médiane, sur 11 algorithmes (1 = meilleur) :

| Famille | GWO | HD-scout | HD-αnoise | v2 | v3 | EGGO | ECFA-HD | IGWO | GGWO | GWO-VPS | GWO-EPD |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Statiques d=10 | 7.7 | 6.7 | 7.3 | 5.8 | 5.0 | 4.8 | 6.0 | 5.0 | **4.3** | 7.5 | 5.8 |
| Dynamiques d=10 | 8.0 | 9.6 | 4.4 | 8.0 | **3.2** | 4.0 | 4.6 | 6.6 | 7.2 | 6.2 | 4.2 |
| Statiques d=30 | 7.3 | 6.3 | 6.2 | 5.2 | 4.8 | 5.0 | 5.3 | 6.5 | **3.7** | 9.3 | 6.3 |
| Dynamiques d=30 | 7.6 | 9.4 | 5.2 | 7.2 | **2.4** | 4.4 | 5.6 | 7.2 | 5.4 | 7.4 | 4.2 |
| Sac à dos, réparation | 9.8 | **2.5** | 10.0 | 2.9 | 9.0 | 3.9 | 7.5 | 6.0 | **2.5** | 8.8 | 3.2 |
| Sac à dos, pénalité | 10.0 | 7.8 | 7.9 | 5.5 | 7.5 | 3.8 | 5.5 | **1.0** | 7.5 | 7.4 | 2.2 |

Les médianes par fonction sont dans `tables/etat_art_resultats.md`.

### Lecture rapide

* **Dynamique** : v3 a le meilleur rang moyen en d = 10 et en d = 30. Elle a la plus petite médiane sur
  `oscillating_ackley` (d = 10 et d = 30), où elle est significativement meilleure que les 10 autres
  approches, et sur `jumping_rastrigin` en d = 30. En d = 10, ECFA-HD a une médiane un peu plus basse sur
  `jumping_rastrigin`, mais la différence n'est pas significative. Sur `jumping_rastrigin`, elle est aussi à égalité
  avec HD-alpha-noise. Elle perd sur `chaos`, où EGGO et
  GWO-EPD obtiennent une erreur environ 5 fois plus petite (27 contre 131) grâce à leurs réinitialisations
  aléatoires, et sur `moving_peaks`, contre IGWO, GWO-VPS, GWO-EPD et EGGO.
* **Fonctions décalées et tournées** (les plus difficiles) : en d = 30, v3 est significativement meilleure
  que les 10 autres approches sur `shifted_rot_ackley`, et que toutes sauf ECFA-HD (égalité) sur
  `shifted_rot_rastrigin`. En d = 10, IGWO est meilleur sur `shifted_rot_ackley`.
* **Statiques non décalées** : GGWO a le meilleur rang moyen, surtout grâce à Schwefel 2.26, où ses éclaireurs
  font le même mouvement que HD-scout, et à Rosenbrock en d = 30. EGGO gagne sur `sphere` à cause du biais vers l'origine.
* **ECFA-HD**, la transposition de Liu et Wang (même jeu, gains fixes et sans lien avec la recherche, donc
  une part de Hawks qui reste à l'ESS 0,57), est l'approche la plus proche de v3. Sur les 22 cas continus,
  v3 gagne 14 fois, fait 7 égalités et ne perd qu'une fois (Schwefel 2.26 en d = 30). Elle n'est jamais
  moins bonne en dynamique. En statique, l'écart est plus faible : 7 victoires, 4 égalités et 1 défaite
  sur 12 cas.
* **Sac à dos avec pénalité** : IGWO et GWO-EPD, qui sont élitistes et gardent toujours la meilleure
  solution, battent v2 sur les 4 instances. Avec la réparation, v2 est à égalité avec les meilleurs (GGWO,
  GWO-EPD, HD-scout).

## Notebook

`etat-de-l-art-comparaison.ipynb` rassemble tout : il relit les résultats de `results/` (ou relance les 30 runs
si `RUN_EXPERIMENTS = True`), affiche les tableaux de médianes avec les signes de Wilcoxon, et trace les
graphiques : boîtes à moustaches, carte des tests de Wilcoxon, bilans V/E/D, rangs moyens, courbes de
convergence, temps de calcul et comportement des mécanismes d'adaptation (proportion de Hawks, proportions
d'EGGO, taille de population de GWO-EPD, actions du Q-learning de GWO-VPS). Il doit être placé dans
`etat-de-l-art/`, à l'intérieur du dossier du projet.

Correctif (7 décembre) : dans la première version d'ECFA-HD, l'imitation comparait les gains des deux joueurs
d'une même partie. Un Dove qui rencontrait un Hawk copiait donc toujours le Hawk, et la part de Hawks
montait à 0,75 au lieu de l'ESS 0,57. Chaque loup joue maintenant contre un adversaire tiré au hasard, puis
compare son gain à celui d'un modèle, ce qui est l'imitation proportionnelle standard. ECFA-HD a été relancé,
et les tableaux ci-dessus tiennent compte de ce correctif.
