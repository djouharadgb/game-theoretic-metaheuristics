"""Tableaux de la comparaison avec l'état de l'art :  python gen_etat_art.py
Lit /home/user/work/results/etat_art_{d10,d30,knap}.pkl (ceux qui existent) et écrit
  T/etat_art_medianes_<mode>.tex  : médianes + signes de Wilcoxon (référence GWO-AHD)
  T/etat_art_bilan.tex            : victoires / égalités / défaites de GWO-AHD contre chaque approche
  T/etat_art_rangs.tex            : rang moyen (selon la médiane) par famille de problèmes
  T/etat_art_resultats.md         : les mêmes résultats en Markdown
Référence : v3 (ahd3) en continu, v2 (ahd2) sur le sac à dos (comme dans le rapport)."""
import sys, os, pickle, numpy as np
from pathlib import Path
sys.path.insert(0, "/home/user/scripts")
from exp import wilcoxon_ranksum, STATIC, DYNAMIC
R = Path("/home/user/work/results")
T = os.environ.get("TABLES", "/mnt/project-files/etat-de-l-art/tables/"); Path(T).mkdir(parents=True, exist_ok=True)
NAMES = {"gwo": "GWO", "scout": "HD-scout", "alpha": "HD-$\\alpha$noise", "ahd2": "v2", "ahd3": "v3",
         "eggo": "EGGO", "ecfa": "ECFA-HD", "igwo": "IGWO", "ggwo": "GGWO", "vps": "GWO-VPS", "epd": "GWO-EPD"}
MDN = {k: v.replace("$\\alpha$", "α") for k, v in NAMES.items()}
NEW = ["eggo", "ecfa", "igwo", "ggwo", "vps", "epd"]
def mk(res):
    idx = {}
    for r in res: idx.setdefault((r["algo"], r["f"]), []).append(r)
    return {k: np.array([r["err"] for r in sorted(v, key=lambda r: r["seed"])]) for k, v in idx.items()}
def sgn(E, ref, a, f):
    p, s = wilcoxon_ranksum(E[(ref, f)], E[(a, f)])
    return "=" if p >= 0.05 or s == 0 else ("+" if s < 0 else "-")
def num(x):
    if x == 0: return "0"
    if 100 <= abs(x) < 1e5: return f"{x:.0f}"
    if 1e-2 <= abs(x) < 100: return f"{x:.3g}".replace(".", "{,}")
    m, e = f"{x:.2e}".split("e"); return f"{m.replace('.', '{,}')}\\mathrm{{e}}{{{int(e)}}}"
def numd(x): return num(x).replace("{,}", ",").replace("\\mathrm{e}{", "e").replace("}", "")
def tt(f): return "\\texttt{" + f.replace("_", "\\_") + "}"

def table_medianes(E, groups, algos, ref, fname):
    others = [a for a in algos if a != ref]; L = []; M = []
    for gname, fs in groups:
        L.append(f"\\multicolumn{{{len(algos)+2}}}{{@{{}}l}}{{\\textit{{{gname}}}}}\\\\")
        M.append(f"\n**{gname}**\n\n| Fonction | " + " | ".join(MDN[a] for a in algos) + " | Wilcoxon (" + ", ".join(MDN[a] for a in others) + ") |\n|" + "---|" * (len(algos) + 2))
        for f in fs:
            meds = {a: np.median(E[(a, f)]) for a in algos}; best = min(meds.values())
            cells, mc = [], []
            for a in algos:
                c = "$" + num(meds[a]) + "$"; d = numd(meds[a])
                if meds[a] == best: c, d = "{\\boldmath" + c + "}", f"**{d}**"
                cells.append(c); mc.append(d)
            s = [sgn(E, ref, a, f) for a in others]
            L.append(tt(f) + " & " + " & ".join(cells) + " & " + " ".join(f"${x}$" for x in s) + "\\\\")
            M.append(f"| {f} | " + " | ".join(mc) + " | " + " ".join(s) + " |")
        L.append("\\midrule")
    L[-1] = "\\bottomrule"
    head = "Fonction & " + " & ".join(NAMES[a] for a in algos) + " & Wilcoxon\\\\"
    open(T + fname, "w").write("\\begin{tabular}{@{}l" + "r" * len(algos) + "c@{}}\n\\toprule\n" + head + "\n\\midrule\n" + "\n".join(L) + "\n\\end{tabular}\n")
    return "\n".join(M)

def wtl(E, funcs, ref, a):
    s = [sgn(E, ref, a, f) for f in funcs]; return s.count("+"), s.count("="), s.count("-")
def rangs(E, funcs, algos):
    """rang moyen selon la médiane (1 = meilleur ; ex aequo -> rang moyen)."""
    rk = np.zeros(len(algos))
    for f in funcs:
        m = np.array([np.median(E[(a, f)]) for a in algos])
        _, inv, cnt = np.unique(m, return_inverse=True, return_counts=True)
        rk += (np.cumsum(cnt) - cnt + (cnt + 1) / 2.0)[inv]
    return rk / len(funcs)

fam, md = [], ["# Comparaison avec l'état de l'art (30 runs, Wilcoxon 5 %)\n",
               "Signes : `+` = GWO-AHD (référence) significativement meilleur, `=` pas de différence, `-` moins bon.\n"]
for mode in ("d10", "d30", "knap"):
    if not (R / f"etat_art_{mode}.pkl").exists(): continue
    d = pickle.load(open(R / f"etat_art_{mode}.pkl", "rb")); E = mk(d["res"]); algos = d["algos"]
    if mode == "knap":
        ref = "ahd2"
        rep = [f for f in d["funcs"] if f.endswith("_rep")]; pen = [f for f in d["funcs"] if f.endswith("_pen")]
        groups = [("Capacité gérée par réparation", rep), ("Capacité gérée par pénalité", pen)]
        fam += [("Sac à dos, réparation", E, rep, ref, algos), ("Sac à dos, pénalité", E, pen, ref, algos)]
    else:
        ref = "ahd3"
        groups = [("Fonctions statiques (erreur finale)", STATIC), ("Fonctions dynamiques (erreur hors ligne)", DYNAMIC)]
        fam += [(f"Statiques $d={mode[1:]}$", E, STATIC, ref, algos), (f"Dynamiques $d={mode[1:]}$", E, DYNAMIC, ref, algos)]
    md.append(f"\n## {mode} (référence : {MDN[ref]})\n" + table_medianes(E, groups, algos, ref, f"etat_art_medianes_{mode}.tex"))
    t = {a: np.mean([r["time"] for r in d["res"] if r["algo"] == a]) for a in algos}
    md.append("\nTemps moyen par run (s) : " + ", ".join(f"{MDN[a]} {t[a]:.2f}" for a in algos))

if fam:
    comp = [a for a in ["gwo", "scout", "alpha"] + NEW]
    L, M = [], ["\n## Bilan V/E/D de GWO-AHD contre chaque approche\n", "| Famille | Réf. | " + " | ".join(MDN[a] for a in comp) + " |", "|" + "---|" * (len(comp) + 2)]
    for name, E, fs, ref, algos in fam:
        cells = ["%d/%d/%d" % wtl(E, fs, ref, a) for a in comp]
        L.append(name + " & " + NAMES[ref] + " & " + " & ".join(cells) + "\\\\")
        M.append(f"| {name.replace('$', '')} | {MDN[ref]} | " + " | ".join(cells) + " |")
    open(T + "etat_art_bilan.tex", "w").write("\\begin{tabular}{@{}ll" + "c" * len(comp) + "@{}}\n\\toprule\nFamille & Réf. & " + " & ".join(NAMES[a] for a in comp) + "\\\\\n\\midrule\n" + "\n".join(L) + "\n\\bottomrule\n\\end{tabular}\n")
    md += M
    L, M = [], ["\n## Rang moyen selon la médiane (1 = meilleur)\n", "| Famille | " + " | ".join(MDN[a] for a in fam[0][4]) + " |", "|" + "---|" * (len(fam[0][4]) + 1)]
    for name, E, fs, ref, algos in fam:
        rk = rangs(E, fs, algos); b = rk.min()
        L.append(name + " & " + " & ".join(("\\textbf{%.1f}" if v == b else "%.1f") % v for v in rk).replace(".", "{,}") + "\\\\")
        M.append(f"| {name.replace('$', '')} | " + " | ".join(("**%.1f**" if v == b else "%.1f") % v for v in rk) + " |")
    open(T + "etat_art_rangs.tex", "w").write("\\begin{tabular}{@{}l" + "c" * len(fam[0][4]) + "@{}}\n\\toprule\nFamille & " + " & ".join(NAMES[a] for a in fam[0][4]) + "\\\\\n\\midrule\n" + "\n".join(L) + "\n\\bottomrule\n\\end{tabular}\n")
    md += M
open(T + "etat_art_resultats.md", "w").write("\n".join(md) + "\n")
print("\n".join(md))
