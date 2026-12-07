"""Approches de l'état de l'art, sur le même banc d'essai et avec le même protocole que exp.py
(N = 30, 15 000 évaluations, graines 0 à 29, mêmes problèmes, même mesure d'erreur).
Les algorithmes déjà testés (gwo, scout, alpha, ahd1/2/3, fixe2/3) passent par exp.call ;
les nouveaux sont chargés depuis src/algorithms/ comme les autres."""
import sys, time
import numpy as np
sys.path.insert(0, "/home/user/scripts")
import exp
from exp import charger, problem, avec_diversite, POP, EVALS, STATIC, DYNAMIC, KNAP_SPECS, wilcoxon_ranksum

eggo = charger("eggo.py", "eggo")                 # Wang et al. 2025 (EGGO)
ecfa = charger("ecfa-hd-gwo.py", "ecfa")          # Liu et Wang 2008 (fourragement Hawk-Dove), transposé au GWO
igwo = charger("igwo.py", "igwo")                 # optimiseur de kSV-IGWO (Afreen et al. 2025)
ggwo = charger("ggwo.py", "ggwo")                 # Grouped GWO (Yang et al. 2017)
vps  = charger("gwo-vps.py", "vps")               # GWO-VPS (Li et al. 2025), cœur Q-learning
epd  = charger("gwo-epd.py", "epd")               # Zhang et al. 2025 (mutation + EPD + NPSR)

NEW = {"eggo": eggo, "ecfa": ecfa, "igwo": igwo, "ggwo": ggwo, "vps": vps, "epd": epd}
BASE = ["gwo", "scout", "alpha", "ahd2", "ahd3"]
ALGOS = BASE + list(NEW)

def call(algo, f, lb, ub, d, seed):
    if algo in NEW:
        return NEW[algo].run(f, lb, ub, d, pop_size=POP, max_evals=EVALS, seed=seed)
    return exp.call(algo, f, lb, ub, d, seed)

def un_run(args):
    """Comme exp.un_run, sans la diversité (elle suppose N évaluations par itération, ce qui
    est faux pour IGWO (2N) et GWO-EPD (population variable))."""
    algo, fname, dim, seed = args
    prob, d = problem(fname, dim)
    prob.reset()
    t0 = time.perf_counter()
    r = call(algo, prob, prob.lb, prob.ub, d, seed)
    dt = time.perf_counter() - t0
    if prob.is_dynamic: err, c = prob.offline_error(), prob.error_curve()[1:]
    else: err, c = r["best_f"] - prob.f_opt, np.array(r["history"]) - prob.f_opt
    return dict(algo=algo, f=fname, seed=seed, err=float(err), time=dt, curve=np.asarray(c, float),
                n_evals=int(r["n_evals"]),
                hawk=float(np.mean(r["hawk_frac"])) if "hawk_frac" in r else np.nan)
