# Comparaison avec l'état de l'art (30 runs, Wilcoxon 5 %)

Signes : `+` = GWO-AHD (référence) significativement meilleur, `=` pas de différence, `-` moins bon.


## d10 (référence : v3)

**Fonctions statiques (erreur finale)**

| Fonction | GWO | HD-scout | HD-αnoise | v2 | v3 | EGGO | ECFA-HD | IGWO | GGWO | GWO-VPS | GWO-EPD | Wilcoxon (GWO, HD-scout, HD-αnoise, v2, EGGO, ECFA-HD, IGWO, GGWO, GWO-VPS, GWO-EPD) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sphere | 1,10e-65 | 4,59e-3 | 6,00e-3 | 2,73e-18 | 1,99e-15 | **1,39e-147** | 2,46e-15 | 9,37e-33 | 1,56e-56 | 1,02e-47 | 8,50e-19 | - + + - - = - - - - |
| rosenbrock | 7,13 | **0,113** | 7,21 | 7,18 | 6,38 | 6,22 | 6,86 | 4,15 | 6,25 | 7,2 | 5,68 | + - + + = + - = + - |
| rastrigin | **0** | 4,03e-4 | **0** | **0** | **0** | **0** | 1,14e-13 | 3,96 | **0** | **0** | 2,02 | - + - - - + + - - + |
| schwefel_2_26 | 2422 | **10,2** | 1375 | 276 | 1474 | 1188 | 1386 | 1354 | 145 | 2070 | 1483 | + - = - - = = - + = |
| shifted_rot_rastrigin | 37 | 27,9 | 11,8 | 17,2 | 9,52 | 35,6 | **9,1** | 20,8 | 21,6 | 34,2 | 12,9 | + + = + + = + + + + |
| shifted_rot_ackley | 4,11 | 8,02 | 3,87 | 1,99 | 0,291 | 1,78 | 0,579 | **0,0931** | 1,27 | 2,89 | 0,436 | + + + + + + - + + = |

**Fonctions dynamiques (erreur hors ligne)**

| Fonction | GWO | HD-scout | HD-αnoise | v2 | v3 | EGGO | ECFA-HD | IGWO | GGWO | GWO-VPS | GWO-EPD | Wilcoxon (GWO, HD-scout, HD-αnoise, v2, EGGO, ECFA-HD, IGWO, GGWO, GWO-VPS, GWO-EPD) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| chaos | 272 | 148 | 133 | 145 | 131 | 27 | 131 | 362 | 141 | 264 | **26,4** | + + = = - = + = + - |
| moving_sphere | 1132 | 9770 | 1195 | 1494 | 1230 | 1271 | 1564 | 970 | 1478 | **490** | 1399 | - + = + = + - + - + |
| jumping_rastrigin | 99,1 | 77,8 | 66,5 | 77,9 | 65,5 | 67,8 | **63,9** | 131 | 71,1 | 102 | 70,8 | + + = + + = + + + + |
| oscillating_ackley | 18,8 | 18,8 | 15 | 17,5 | **14,4** | 16,8 | 14,7 | 18,6 | 18,1 | 18,8 | 17,3 | + + + + + + + + + + |
| moving_peaks | 62,7 | 73,8 | 62,3 | 64,1 | 56,7 | 50,5 | 60,8 | **38,8** | 63,8 | 49,2 | 50,3 | + + + + - + - + - - |

Temps moyen par run (s) : GWO 0.35, HD-scout 0.28, HD-αnoise 0.23, v2 0.13, v3 0.12, EGGO 0.22, ECFA-HD 0.44, IGWO 0.17, GGWO 0.11, GWO-VPS 0.15, GWO-EPD 0.23

## d30 (référence : v3)

**Fonctions statiques (erreur finale)**

| Fonction | GWO | HD-scout | HD-αnoise | v2 | v3 | EGGO | ECFA-HD | IGWO | GGWO | GWO-VPS | GWO-EPD | Wilcoxon (GWO, HD-scout, HD-αnoise, v2, EGGO, ECFA-HD, IGWO, GGWO, GWO-VPS, GWO-EPD) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sphere | 2,82e-31 | 0,0193 | 5,79e-20 | 2,53e-15 | 2,19e-13 | **6,92e-143** | 5,35e-9 | 3,29e-14 | 3,47e-27 | 9,25e-19 | 5,17e-10 | - + - - - + - - - + |
| rosenbrock | 27,2 | **0,273** | 27,2 | 27,2 | 26,8 | 27,1 | 27,1 | 25,7 | 12,1 | 28 | 26 | + - + + = + - - + - |
| rastrigin | **0** | 8,57e-3 | **0** | **0** | 9,66e-13 | **0** | 1,12e-6 | 29,1 | **0** | 3,19 | 6,3 | - + - - - + + - + + |
| schwefel_2_26 | 9752 | **22,6** | 6214 | 697 | 6424 | 3634 | 6103 | 7891 | 591 | 8422 | 6743 | + - = - - - + - + = |
| shifted_rot_rastrigin | 195 | 153 | 90,1 | 110 | 62,1 | 161 | **59,8** | 122 | 142 | 174 | 73 | + + + + + = + + + + |
| shifted_rot_ackley | 7,86 | 8,49 | 9,88 | 6,74 | **2,92** | 7,2 | 3,65 | 4,24 | 6,08 | 13,1 | 4,42 | + + + + + + + + + + |

**Fonctions dynamiques (erreur hors ligne)**

| Fonction | GWO | HD-scout | HD-αnoise | v2 | v3 | EGGO | ECFA-HD | IGWO | GGWO | GWO-VPS | GWO-EPD | Wilcoxon (GWO, HD-scout, HD-αnoise, v2, EGGO, ECFA-HD, IGWO, GGWO, GWO-VPS, GWO-EPD) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| chaos | 272 | 148 | 133 | 145 | 131 | 27 | 131 | 362 | 141 | 264 | **26,4** | + + = = - = + = + - |
| moving_sphere | 7283 | 51950 | 9092 | 8402 | 6652 | 8228 | 8645 | **5713** | 7824 | 9824 | 7109 | + + + + + + - + + + |
| jumping_rastrigin | 360 | 313 | 299 | 323 | **297** | 309 | 307 | 476 | 308 | 352 | 309 | + + = + + + + + + + |
| oscillating_ackley | 19,3 | 19,5 | 18,7 | 19 | **18,6** | 19 | 18,8 | 19,6 | 19,2 | 19,3 | 19,4 | + + + + + + + + + + |
| moving_peaks | 86,8 | 135 | 92,7 | 92,9 | 79,5 | 72,6 | 96 | 66,4 | 81,1 | **59,1** | 67,9 | + + + + - + - = - - |

Temps moyen par run (s) : GWO 0.38, HD-scout 0.33, HD-αnoise 0.27, v2 0.14, v3 0.14, EGGO 0.25, ECFA-HD 0.42, IGWO 0.21, GGWO 0.13, GWO-VPS 0.17, GWO-EPD 0.26

## knap (référence : v2)

**Capacité gérée par réparation**

| Fonction | GWO | HD-scout | HD-αnoise | v2 | v3 | EGGO | ECFA-HD | IGWO | GGWO | GWO-VPS | GWO-EPD | Wilcoxon (GWO, HD-scout, HD-αnoise, v3, EGGO, ECFA-HD, IGWO, GGWO, GWO-VPS, GWO-EPD) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| knap100_uncor_rep | 14,4 | **0,0933** | 12,1 | 0,117 | 9,94 | 0,14 | 7,8 | 1,81 | **0,0933** | 10,1 | 0,14 | + = + + + + + = + = |
| knap100_strong_rep | 4,08 | **0** | 3,95 | **0** | 3,72 | **0** | 2,55 | 0,933 | **0** | 4,14 | **0** | + = + + = + + = + = |
| knap200_strong_rep | 4,98 | **0** | 5 | **0** | 4,95 | **0** | 4,13 | 2,11 | **0** | 4,8 | **0** | + = + + = + + = + = |
| knap500_weak_rep | 6,32 | **7,40e-3** | 6,33 | **7,40e-3** | 6,36 | 0,0148 | 6,32 | 2,5 | **7,40e-3** | 6,21 | **7,40e-3** | + = + + + + + = + = |

**Capacité gérée par pénalité**

| Fonction | GWO | HD-scout | HD-αnoise | v2 | v3 | EGGO | ECFA-HD | IGWO | GGWO | GWO-VPS | GWO-EPD | Wilcoxon (GWO, HD-scout, HD-αnoise, v3, EGGO, ECFA-HD, IGWO, GGWO, GWO-VPS, GWO-EPD) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| knap100_uncor_pen | 20,4 | 11,1 | 15,3 | 10,1 | 12,3 | 11,2 | 10,5 | **5,24** | 11,2 | 17,4 | 5,95 | + + + + + = - + + - |
| knap100_strong_pen | 5,54 | 5,66 | 5,29 | 5,38 | 5,26 | 3,73 | 4,37 | **2,24** | 5,46 | 5,29 | 3,75 | = = = = - - - = = - |
| knap200_strong_pen | 6,25 | 6,1 | 5,95 | 6,03 | 6,08 | 4,68 | 5,55 | **3,47** | 6,08 | 5,96 | 4,57 | = = = = - - - = = - |
| knap500_weak_pen | 8,79 | 8,04 | 8,93 | 7,88 | 8,8 | 7,77 | 8,88 | **5,72** | 8,12 | 8,76 | 7,06 | + = + + = + - + + - |

Temps moyen par run (s) : GWO 0.16, HD-scout 0.73, HD-αnoise 0.69, v2 0.21, v3 0.19, EGGO 0.26, ECFA-HD 0.23, IGWO 0.46, GGWO 0.20, GWO-VPS 0.25, GWO-EPD 0.32

## Bilan V/E/D de GWO-AHD contre chaque approche

| Famille | Réf. | GWO | HD-scout | HD-αnoise | EGGO | ECFA-HD | IGWO | GGWO | GWO-VPS | GWO-EPD |
|---|---|---|---|---|---|---|---|---|---|---|
| Statiques d=10 | v3 | 4/0/2 | 4/0/2 | 3/2/1 | 2/1/3 | 3/3/0 | 2/1/3 | 2/1/3 | 4/0/2 | 2/2/2 |
| Dynamiques d=10 | v3 | 4/0/1 | 5/0/0 | 2/3/0 | 2/1/2 | 3/2/0 | 3/0/2 | 4/1/0 | 3/0/2 | 3/0/2 |
| Statiques d=30 | v3 | 4/0/2 | 4/0/2 | 3/1/2 | 2/1/3 | 4/1/1 | 4/0/2 | 2/0/4 | 5/0/1 | 4/1/1 |
| Dynamiques d=30 | v3 | 5/0/0 | 5/0/0 | 3/2/0 | 3/0/2 | 4/1/0 | 3/0/2 | 3/2/0 | 4/0/1 | 3/0/2 |
| Sac à dos, réparation | v2 | 4/0/0 | 0/4/0 | 4/0/0 | 2/2/0 | 4/0/0 | 4/0/0 | 0/4/0 | 4/0/0 | 0/4/0 |
| Sac à dos, pénalité | v2 | 2/2/0 | 1/3/0 | 2/2/0 | 1/1/2 | 1/1/2 | 0/0/4 | 2/2/0 | 2/2/0 | 0/0/4 |

## Rang moyen selon la médiane (1 = meilleur)

| Famille | GWO | HD-scout | HD-αnoise | v2 | v3 | EGGO | ECFA-HD | IGWO | GGWO | GWO-VPS | GWO-EPD |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Statiques d=10 | 7.7 | 6.7 | 7.3 | 5.8 | 5.0 | 4.8 | 6.0 | 5.0 | **4.3** | 7.5 | 5.8 |
| Dynamiques d=10 | 8.0 | 9.6 | 4.4 | 8.0 | **3.2** | 4.0 | 4.6 | 6.6 | 7.2 | 6.2 | 4.2 |
| Statiques d=30 | 7.3 | 6.3 | 6.2 | 5.2 | 4.8 | 5.0 | 5.3 | 6.5 | **3.7** | 9.3 | 6.3 |
| Dynamiques d=30 | 7.6 | 9.4 | 5.2 | 7.2 | **2.4** | 4.4 | 5.6 | 7.2 | 5.4 | 7.4 | 4.2 |
| Sac à dos, réparation | 9.8 | **2.5** | 10.0 | 2.9 | 9.0 | 3.9 | 7.5 | 6.0 | **2.5** | 8.8 | 3.2 |
| Sac à dos, pénalité | 10.0 | 7.8 | 7.9 | 5.5 | 7.5 | 3.8 | 5.5 | **1.0** | 7.5 | 7.4 | 2.2 |
