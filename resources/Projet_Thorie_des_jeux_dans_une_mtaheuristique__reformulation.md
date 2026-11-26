# Projet : Théorie des jeux dans une métaheuristique — reformulation

Projet IVM2 2026, proposé par Dr Djamila Dahmani.

## 1. L'idée

Des algorithmes comme le PSO ou les algorithmes génétiques cherchent de bonnes solutions à des problèmes difficiles. À l'intérieur, il y a des **choix normalement figés** : quel opérateur utiliser, combien explorer ou affiner. Le projet consiste à laisser **un jeu décider de ces choix automatiquement pendant l'exécution de l'algorithme**, puis à vérifier si cela aide vraiment.

> **En une phrase :** algorithme classique contre le même algorithme dont les choix sont pilotés par un jeu. Lequel trouve les meilleures solutions ?

## 2. Le but

Ce n'est pas de trouver un équilibre de Nash. Le but est de **mieux résoudre des problèmes d'optimisation (ou plus vite)** grâce à une composante de théorie des jeux, et de **mesurer honnêtement** l'apport, y compris les cas où il n'y en a pas.

## 3. Le résultat final

À la fin, vous livrez :

- **Un projet Python** avec l'algorithme de base, la composante « théorie des jeux », les problèmes et les expériences, dans des modules séparés.
- **Des tableaux de résultats** par problème : meilleure valeur, moyenne, écart-type, taux de succès, vitesse de convergence, temps de calcul (sur 30 exécutions chacun).
- **Des tests statistiques** (Wilcoxon) comparant votre hybride aux références.
- **Des graphiques** : courbes de convergence moyennes, et évolution des proportions de stratégies au fil des générations.
- **Un rapport** avec : état de l'art (partie A), modélisation (B), implémentation (C), expérimentation (E), analyse (F).

## 4. Étapes de réalisation

| Étape | Ce que vous faites | Partie du sujet |
| --- | --- | --- |
| 1 | Lire 3 ou 4 articles clés (par exemple Leboucher et al. 2018 sur PSO + théorie des jeux évolutionnaire) | A |
| 2 | Choisir la métaheuristique (suggestion : PSO) et le modèle de jeu (suggestion : jeu évolutionnaire avec dynamique du réplicateur) | A et B |
| 3 | Définir le jeu : qui sont les joueurs, leurs stratégies, comment les gains sont calculés et normalisés, comment les proportions sont mises à jour, et ce que cela change dans l'algorithme | B |
| 4 | Implémenter d'abord l'algorithme classique et vérifier qu'il fonctionne | C |
| 5 | Implémenter les problèmes (Rastrigin, Rosenbrock, plus une autre famille) | C |
| 6 | Ajouter la composante « jeu » à l'algorithme | C |
| 7 | Essai pilote : quelques exécutions pour vérifier que tout se comporte raisonnablement | E |
| 8 | Expériences complètes : 30 exécutions par méthode et par problème, en sauvegardant tous les résultats et les proportions de stratégies à chaque génération | E |
| 9 | Étude de sensibilité : faire varier les paramètres principaux et observer ce qui change | E |
| 10 | Tests statistiques, puis graphiques | E et F |
| 11 | Rédiger la discussion : quand l'hybridation aide, n'aide pas, ou coûte trop cher | F |

**Plan concret suggéré :** PSO comme algorithme, stratégies = quelques réglages de paramètres du PSO (par exemple « explorer davantage » contre « affiner davantage »), dynamique du réplicateur comme règle de mise à jour, et Rastrigin + Rosenbrock + une instance du sac à dos comme problèmes. C'est une suggestion, pas une obligation.

## 5. Définitions (très simples)

**Problème d'optimisation :** trouver la meilleure option parmi un nombre énorme d'options (la valeur la plus basse, le trajet le plus court).

**Solution :** une réponse possible au problème (un trajet précis, un ensemble précis de nombres).

**Fitness / fonction objectif :** un score qui dit à quel point une solution est bonne.

**Métaheuristique :** une méthode d'essais et d'erreurs intelligente qui améliore plusieurs propositions pas à pas, au lieu de tout vérifier.

**PSO (optimisation par essaim de particules) :** de nombreuses « particules » se déplacent dans l'espace de recherche. Chacune est attirée vers le meilleur endroit qu'elle a trouvé et vers le meilleur endroit trouvé par tout le groupe.

**Algorithme génétique :** une population de solutions qui se « reproduisent » et « mutent » de génération en génération. Les meilleures survivent.

**Génération / itération :** un tour de l'algorithme.

**Exploration :** chercher largement dans de nouveaux endroits.

**Exploitation :** chercher avec soin autour d'un endroit qui paraît déjà bon.

**Minimum local :** un point qui paraît le meilleur dans son voisinage, mais qui ne l'est pas globalement.

**Fonction de benchmark :** une formule mathématique dont la meilleure réponse est connue, utilisée pour tester les algorithmes équitablement.

**Rastrigin :** un benchmark avec *beaucoup de petits pièges* (minima locaux). Il teste l'exploration.

**Rosenbrock :** un benchmark avec *une longue vallée étroite* qui mène à la réponse. Il teste la progression précise et soigneuse.

**Théorie des jeux :** les mathématiques des situations où plusieurs joueurs font des choix et où le résultat dépend des choix de tous.

**Joueur :** celui (ou ce) qui fait un choix dans le jeu. Dans votre projet, ce peut être un opérateur ou un groupe de particules.

**Stratégie :** un choix que le joueur peut faire (par exemple « explorer » ou « affiner »).

**Gain :** la récompense qu'un joueur reçoit pour son choix. Dans votre projet, ce peut être « de combien cette stratégie a amélioré les solutions ».

**Normalisation :** remettre les gains à une échelle commune (comme de 0 à 1) pour pouvoir les comparer équitablement.

**Théorie des jeux évolutionnaire (EGT) :** la théorie des jeux appliquée à des populations, où les stratégies qui rapportent plus deviennent plus fréquentes avec le temps.

**Dynamique du réplicateur :** la règle de cette croissance. Une stratégie qui gagne plus que la moyenne obtient une part plus grande au tour suivant, et une qui gagne moins obtient une part plus petite.

**Équilibre de Nash :** une situation où personne ne peut faire mieux en changeant seulement son propre choix. C'est une notion voisine, mais ce n'est *pas* votre objectif.

**Algorithme de référence (baseline) :** les algorithmes classiques auxquels vous vous comparez.

**Exécutions indépendantes :** répéter l'expérience plusieurs fois depuis zéro (30 ici), car ces algorithmes sont aléatoires et une seule exécution ne prouve rien.

**Taux de succès :** le pourcentage d'exécutions qui ont atteint une qualité cible.

**Courbe de convergence :** un graphique qui montre comment la meilleure valeur s'améliore au fil du temps.

**Test de Wilcoxon :** un test statistique qui dit si la différence entre deux algorithmes est réelle ou simplement due au hasard.

**Étude de sensibilité :** modifier un paramètre à la fois pour voir à quel point il influence les résultats.

**Ablation :** tester une version sans votre composante « jeu » pour voir ce qu'elle apporte réellement.

## 6. Par où commencer cette semaine

1. Lire l'article de Leboucher et al. (l'exemple le plus proche de votre projet).
2. Décider : PSO et EGT avec dynamique du réplicateur, oui ou non ?
3. Écrire en 5 lignes vos joueurs, vos stratégies et votre gain.
