# GWO-AHD: Game Theory in a Metaheuristic

**Grey Wolf Optimizer with an adaptive Hawk-Dove game**

Master's project (M2 IV, Département d'IA&SD, Faculty of Computer Science, USTHB, academic year 2026–2027).

- **Supervisor:** Mme. Djamila Dahmani
- **Students:** DEGHBAR Djouhra, DEKKICHE Nesrine, FERRANI Assia Lyna, SAADOUNE Sara
- **Report:** [`reports/rapport_thj_v_final.pdf`](reports/rapport_thj_v_final.pdf) (in French)
- **Slides:** [Figma deck](https://www.figma.com/slides/a21EZbkgXqxhdixF3OEcX8)
- **Assignment:** [`resources/Projet IVM2_2026.pdf`](resources/Projet%20IVM2_2026.pdf)

---

## The idea in short

In the standard Grey Wolf Optimizer (GWO), the balance between exploration and exploitation is controlled by one parameter, `a(t)`, which decreases from 2 to 0 on a fixed schedule. It ignores the state of the search: if the pack is stuck in a poor valley, GWO still reduces exploration.

**GWO-AHD** lets the ω wolves play a population Hawk-Dove game:

| Hawk-Dove game | Meaning in GWO |
|---|---|
| Players | the ω wolves (N − 3); α, β and δ do not play |
| Hawk | explore (scout move in v1/v2, alpha-noise move in v3) |
| Dove | exploit (standard GWO move) |
| Resource V | value of exploration |
| Conflict cost K | cost of excessive exploration |
| x | proportion of Hawks |

The payoff matrix (0 < V < K) gives the mixed equilibrium (ESS) **x\* = V / K**. The proportion of Hawks follows the replicator dynamics:

```
x_{t+1} = clip( x_t + η · x_t (1 − x_t) (V_t − K x_t) / 2 ,  x_min , x_max )
```

**The contribution: V is adaptive.** In the classic game, and in the GWO-HD paper (Dras & Pilszczek, 2026), V is fixed, so the equilibrium is fixed too. In GWO-AHD v2 and v3, V_t comes from a stagnation counter:

```
s_t = 0 if the best value improved, otherwise s_{t−1} + 1
V_t = clip(s_t / S, V_min, 1)
```

When the search progresses, V_t drops and fewer wolves explore. When it stalls, or a dynamic landscape changes, V_t rises and more wolves become Hawks. With K = 1.2, x\* ranges from 0.08 to 0.83.

### The three versions

| Version | File | V_t | K | η | Hawk move |
|---|---|---|---|---|---|
| v1 | `src/algorithms/gwo-ahd.py` | `clip(1 − G_t, V_min, 1)`, G_t = smoothed (EMA, β = 0.2) normalised improvement | 2 | 1 | scout, A = 2a·r1 − a |
| v2 | `src/algorithms/gwo-ahd-v2.py` | stagnation counter, S = 20 | 1.2 | 3 | scout, A ∈ (−2, 2) |
| v3 (final, continuous) | `src/algorithms/gwo-ahd-v3.py` | same as v2 | 1.2 | 3 | alpha-noise, σ = 0.1·(ub − lb) |

Shared parameters: V_min = 0.1, x_min = 0.05, x_max = 0.95. These were fixed before the experiments and not tuned per function. `gwo-ahd-v3.py` with `hawk_move="scout"` reproduces v2.

---

## Repository structure

```
game-theoretic-metaheuristics/
├── src/
│   ├── algorithms/
│   │   ├── gwo-ahd.py            GWO-AHD v1
│   │   ├── gwo-ahd-v2.py         GWO-AHD v2
│   │   ├── gwo-ahd-v3.py         GWO-AHD v3 (final version)
│   │   ├── hawk-dove-gwo.py      GWO-HD baseline (paper), variants "scout" and "alpha_noise"
│   │   └── rep_dynamics.py       replicator dynamics helper (see note below)
│   └── functions/                benchmark problems
│       ├── __init__.py           get_benchmark(), STATIC, DYNAMIC, dim_for(), is_dynamic()
│       ├── base.py               common problem structure (function, bounds, known minimum)
│       ├── unimodal.py           sphere, schwefel_2_22, rosenbrock
│       ├── multimodal.py         rastrigin, ackley, griewank, schwefel_2_26, levy
│       ├── shifted.py            shifted + rotated versions (seeded)
│       └── dynamic.py            5 dynamic functions + offline error
├── experiments/                  Jupyter notebooks (one per step, see below)
├── etat-de-l-art/                comparison with the state-of-the-art approaches
├── reports/
│   └── rapport_thj_v_final.pdf   final report (French)
├── resources/
│   ├── articles/                 reference papers
│   ├── articles.md               list of the reference papers
│   ├── GWO.md                    notes on the Grey Wolf Optimizer
│   └── Projet IVM2_2026.pdf      assignment
├── .gitignore
├── requirements.txt
└── README.md
```

### `experiments/`

| Notebook | What it does |
|---|---|
| `gwo-vs-gwo-hd.ipynb` | Step 0: our re-implementation of GWO-HD (scout and alpha-noise) against standard GWO |
| `gwo-ahd-v2-experiments-scout.ipynb` | v2 (scout Hawks) against GWO, GWO-HD scout, v1 and the ablation |
| `gwo-ahd-v2-alpha-noise.ipynb` | v2 against both paper variants, including GWO-HD alpha-noise |
| `gwo-ahd-v3-experiments-d10.ipynb` | v3 (final version), continuous functions, d = 10 |
| `gwo-ahd-v3-experiments-d30.ipynb` | v3, continuous functions, d = 30 |
| `gwo-ahd-v3-continu-et-discret.ipynb` | v3 on continuous functions and on the knapsack |
| `gwo-ahd-discret.ipynb` | 0/1 knapsack (`SacADos` class, threshold decoding, exact optimum by dynamic programming) |
| `test_egt_gwo.ipynb` | test notebook for an evolutionary-game-theory GWO (see note below) |

### `etat-de-l-art/`

Compares GWO-AHD with the approaches from chapter 2 of the report: EGGO, a Hawk-Dove foraging approach (Liu & Wang 2008, transposed to GWO as "ECFA-HD"), IGWO (the optimiser of kSV-IGWO), Grouped GWO, GWO-VPS and GWO-EPD, with the same protocol as the report. The ECFA-HD results were corrected on 7 December (its imitation rule now uses a random opponent, so its Hawk share stays at the ESS 0.57). See the README inside that folder (French) for the details and the assumptions made for each paper.

### Notes

- **`rep_dynamics.py` and `test_egt_gwo.ipynb`:** these two files are not described in the report. Judging by their names, they hold the replicator dynamics and a test of a GWO driven by evolutionary game theory. *(To be completed by the team.)*
- **`gwo.py`:** the notebooks load the standard GWO from `src/algorithms/gwo.py`, which is not in `src/algorithms/`. Add it there before running the notebooks (a version is in `etat-de-l-art/algorithms/gwo.py` if that folder has it).

---

## Installation

Python 3.8 or newer. The algorithms and problems only use the standard library and **NumPy**. **Matplotlib** and **Jupyter** are used for the notebooks and figures. SciPy is not needed: the Wilcoxon test is coded by hand and gives the same p-values as `scipy.stats.mannwhitneyu`.

```bash
git clone <repository URL>
cd game-theoretic-metaheuristics
python -m venv .venv
# Windows: .venv\Scripts\activate     Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Running

### Notebooks

```bash
jupyter notebook experiments/
```

Each notebook finds the project root by itself: when it runs from `experiments/`, it uses the parent folder, so `from src.functions import ...` and `src/algorithms/*.py` are found. Settings (dimension, number of runs, budget) are in the first code cell. A full notebook runs 30 runs per algorithm and per function, so it can take a while.

### Using an algorithm directly

Run this from the repository root. The algorithm files have dashes in their names, so they are loaded by path:

```python
import importlib.util
from src.functions import get_benchmark

spec = importlib.util.spec_from_file_location("gwo_ahd_v3", "src/algorithms/gwo-ahd-v3.py")
ahd3 = importlib.util.module_from_spec(spec); spec.loader.exec_module(ahd3)

prob = get_benchmark("rastrigin", dim=10)
res = ahd3.run(prob, prob.lb, prob.ub, 10, pop_size=30, max_evals=15000, seed=0)
print(res["best_f"])
```

Every algorithm has the same interface: `run(func, lb, ub, dim, pop_size=30, max_evals=15000, seed=0, ...)`. The result dictionary also has the history and, for GWO-AHD, the game curves (`hawk_ratio` = x_t, `V`, `stagnation`, `hawk_frac`).

Dynamic functions need `pop_size` and a `reset()` before each run; their measure is the offline error:

```python
prob = get_benchmark("jumping_rastrigin", dim=10, pop_size=30)
prob.reset()
res = ahd3.run(prob, prob.lb, prob.ub, 10, seed=0)
print(prob.offline_error())
```

`chaos` only exists in 2 variables (`dim_for("chaos", 10)` returns 2).

---

## Experimental protocol

- **Population** N = 30, **budget** 15,000 evaluations (499 iterations), **30 independent runs** per configuration (seeds 0 to 29).
- **Family 1a, static continuous functions (6):** `sphere`, `rosenbrock`, `rastrigin`, `schwefel_2_26`, `shifted_rot_rastrigin`, `shifted_rot_ackley`.
- **Family 1b, dynamic continuous functions (5):** `chaos` (from the GWO-HD paper, 2 variables), `moving_sphere`, `jumping_rastrigin` (jumps every 50 iterations), `oscillating_ackley` (period 100), `moving_peaks` (10 cones, change every 50 iterations).
- Continuous functions in d = 10, then the final version in d = 30 with the same budget.
- **Family 2, 0/1 knapsack:** 4 Pisinger-type instances (`knap100_uncor`, `knap100_strong`, `knap200_strong`, `knap500_weak`), each with **repair** and with **penalty**, so 8 cases. A position in [0, 1]^n is decoded by threshold (bit = 1 if x > 0.5); the exact optimum is computed by dynamic programming.
- **Measures:** final error (static), Branke's offline error (dynamic), gap to the optimum in % (knapsack); best, mean, std, median, worst; success rate; convergence curves; Hawk proportion, V_t and diversity; computation time.
- **Statistics:** for each function, the 30 runs of two algorithms are compared with the **Wilcoxon rank-sum test (also called Mann-Whitney)**, two-sided, at 5 %. It does not assume the errors are normally distributed, and it compares two independent groups of runs. In the tables, `+` means our version is significantly better, `=` no significant difference, `−` significantly worse. Totals are given as wins / ties / losses (W/T/L).
- **Baselines:** standard GWO; GWO-HD scout and GWO-HD alpha-noise (paper parameters V = 40, C = 70, l0 = 5); and an **ablation**: the same GWO-AHD version with a *fixed* Hawk probability equal to the mean Hawk proportion of the adaptive version on the same function. If the ablation does as well, the game adds nothing.

---

## Key results (as stated in the report)

**In one sentence:** v3 is our best version on continuous problems, especially dynamic ones; v2 is best on the knapsack; the game costs little time; and a well-chosen fixed Hawk proportion does almost as well as the game, whose main value is to find that proportion by itself.

### The story: GWO-HD → v1 → v2 → v3

1. **GWO-HD (the reference paper)** does not beat plain GWO on our wider benchmark. Its game only looks at the types of neighbours, not at whether the search is progressing.
2. **v1:** V_t came from an improvement measure that stayed almost constant, so the game did not adapt. Its ablation does as well (2 / 9 / 0).
3. **v2:** V_t comes from a stagnation counter, and the game finally reacts (8 / 3 / 0 against its ablation). But its scout Hawks lose to GWO-HD alpha-noise on the dynamic functions.
4. **v3:** same game as v2, but the Hawks use the alpha-noise move (search around α). This is the final continuous version.

### W/T/L in d = 10, over the 11 continuous functions

| Our version against… | v1 | v2 | v3 |
|---|---|---|---|
| Standard GWO | 5 / 2 / 4 | 6 / 3 / 2 | **8 / 0 / 3** |
| GWO-HD scout | 6 / 1 / 4 | 7 / 2 / 2 | **9 / 0 / 2** |
| GWO-HD alpha-noise | – | 4 / 1 / 6 | **5 / 5 / 1** |
| Ablation (fixed Hawk proportion) | 2 / 9 / 0 | **8 / 3 / 0** | 2 / 7 / 2 |

- v3 has the best median on three dynamic functions (`chaos`, `jumping_rastrigin`, `moving_peaks`) and loses no dynamic function to alpha-noise.
- GWO stays better on `sphere` and `moving_sphere`; scout is best on `schwefel_2_26` and `rosenbrock`.
- **d = 30:** the result holds. v3 beats GWO and GWO-HD scout on 9 of 11 functions, and GWO on all 5 dynamic functions (e.g. `shifted_rot_rastrigin`: median 62.1 against 195 for GWO).

### Knapsack (discrete)

v2 wins: it has no `−` in the table. With repair it gets almost to the optimum, while v3, alpha-noise and GWO stay several % away. The reason: an item only enters or leaves the bag when its coordinate crosses 0.5, and the small alpha-noise steps rarely do that; the big scout jumps do. v2 ties its ablation and HD-scout in almost every case, so **in the discrete case, the scout move makes the difference, not the game.**

### Comparison with the state of the art

GWO-AHD (v3 on continuous, v2 on knapsack) against EGGO, ECFA-HD, IGWO, GGWO, GWO-VPS and GWO-EPD, same protocol:

- **Dynamic functions:** v3 has the best mean rank of the 11 algorithms, in d = 10 and d = 30.
- **Static functions:** v3 is not the best; GGWO ranks higher, mainly thanks to `schwefel_2_26`.
- **ECFA-HD** (same game, but with a fixed V; corrected version): v3 beats it on 14 of the 22 continuous cases and loses only once. This supports a V_t that follows the search.
- **Knapsack with penalty:** the elitist IGWO and GWO-EPD beat v2 on all 4 instances.

Details are in the report and in [`etat-de-l-art/`](etat-de-l-art/).

### Computation time (mean per run, one core)

| Algorithm | Static (6) | Dynamic (4, without `chaos`) | Knapsack (2) |
|---|---|---|---|
| GWO | 80 ms (×1.00) | 152 ms (×1.00) | 201 ms (×1.00) |
| HD-scout | 272 ms (×3.41) | 343 ms (×2.25) | 619 ms (×3.07) |
| HD-alpha-noise | 214 ms (×2.68) | 286 ms (×1.88) | 564 ms (×2.80) |
| v2 | 102 ms (×1.27) | 178 ms (×1.16) | 283 ms (×1.41) |
| v3 | 98 ms (×1.22) | 175 ms (×1.15) | 246 ms (×1.22) |

Our game only draws one random number per wolf and updates one number x_t per iteration. GWO-HD computes the distances between all pairs of wolves at every iteration.

### Sensitivity

The game parameters (S, K, η) change the results little, except at extreme values. The most sensitive parameter is the Hawk noise amplitude σ: too small, and the Hawks barely explore.

### When the game helps

| Situation | Does the game help? | Why |
|---|---|---|
| Dynamic functions | yes | after each change, the counter restarts exploration |
| Shifted and rotated functions | yes | the game restarts exploration when GWO stops |
| Optimum at the centre (`sphere`, `rastrigin`) | no | GWO alone already converges; Hawks slow it down |
| Very deceptive function (`schwefel_2_26`) | a little | it needs a move that goes far (scout) |
| Knapsack | no (for the game) | the gain comes from the scout move; v2 ties its ablation |
| Against a well-tuned fixed proportion | a little | with alpha-noise, the ablation does almost as well |

### Lessons from the report

1. **The Hawk move must fit the type of problem:** alpha-noise for continuous problems, scout for discrete ones.
2. **The game's main value is to find the right amount of exploration by itself**, and to change it when the problem changes.
3. **Always compare with a fixed proportion (ablation)** to know whether the game really helps.

---

## References

- S. Mirjalili, S. M. Mirjalili, A. Lewis, "Grey Wolf Optimizer", *Advances in Engineering Software*, 69, 46–61, 2014.
- J. Dras, P. Pilszczek, "Hawk-Dove Dynamics in Continuous Spaces: Escaping Local Optima via Game-Theoretic Swarm Regulation", IVUS 2026, CEUR-WS vol. 4317, 2026.
- J. Maynard Smith, G. R. Price, "The logic of animal conflict", *Nature*, 246, 15–18, 1973.
- P. D. Taylor, L. B. Jonker, "Evolutionary stable strategies and game dynamics", *Mathematical Biosciences*, 40, 145–156, 1978.

The full bibliography, including the state-of-the-art papers, is in the report.
