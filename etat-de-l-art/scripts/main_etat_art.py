"""Lance la comparaison avec l'état de l'art :  python main_etat_art.py d10 | d30 | knap
Résultats : /home/user/work/results/etat_art_<mode>.pkl"""
import sys, pickle, time
from pathlib import Path
from multiprocessing import Pool
sys.path.insert(0, "/home/user/scripts")
from exp_etat_art import *
mode = sys.argv[1]; SEEDS = list(range(30)); OUT = Path("/home/user/work/results"); OUT.mkdir(exist_ok=True)
def go(tasks, procs=4):
    with Pool(procs) as pool: return pool.map(un_run, tasks, chunksize=4)
t0 = time.time()
if mode in ("d10", "d30"):
    dim = int(mode[1:]); funcs = STATIC + DYNAMIC
    res = go([(a, f, dim, s) for f in funcs for a in ALGOS for s in SEEDS])
elif mode == "knap":
    funcs = [f"{n}_{m}" for m in ("rep", "pen") for n, *_ in KNAP_SPECS]
    res = go([(a, f, 0, s) for f in funcs for a in ALGOS for s in SEEDS])
pickle.dump(dict(res=res, algos=ALGOS, funcs=funcs), open(OUT / f"etat_art_{mode}.pkl", "wb"))
print(mode, "fini en", round(time.time() - t0), "s")
