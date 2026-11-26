Here are resources grouped by the parts of your project, with the most directly useful ones first. I'd suggest an evolutionary game (strategies = operators, replicator dynamics as the update rule) on a GA or PSO. It is the most documented combination, and it maps cleanly onto your Part B.

## Closest existing work (Part A: hybrid approaches)

- **Leboucher, Shin, Chelouah et al., "An enhanced particle swarm optimization method integrated with evolutionary game theory", IEEE Transactions on Games, 10(2), 2018.** It improves PSO with evolutionary game theory to speed up convergence and cut computational load, and it is tested on continuous benchmark problems. The weighting parameters of PSO become a well-defined game problem, and in the C-EGPSO variant each particle adapts its own strategy. This is probably your best template, since it uses the same benchmark style your project asks for (Rastrigin, Rosenbrock).
- **Strategy Dynamics PSO (SDPSO)**, by Ziang Liu et al. It combines four improved PSO versions and uses replicator dynamics to dynamically pick the effective ones. I only found it cited inside another paper (the FSRO paper, arXiv 2403.18835), so look up the original before citing it.
- **Sefrioui & Périaux, "Nash genetic algorithms: examples and applications", CEC 2000.** Nash GAs use non-cooperative game theory for multi-objective optimization. This is the classic reference on the "players = sub-populations" approach.
- **Rezaee, "Evolutionary Algorithms for Computing Nash Equilibria in Dynamic Games", arXiv:2601.02397 (2025).** It proposes a co-evolutionary GA and a hybrid GA-PSO. It is recent and useful for the reverse direction (metaheuristics solving games).
- **Anderson, Pfrommer, Sojoudi, "Approximately Gaussian Replicator Flows", arXiv:2406.19529.** It recasts nonconvex optimization as a population game, with replicator dynamics replacing handcrafted evolution heuristics. This one is more theoretical but good for your state of the art.
- **Operator-level game dynamics in many-objective EAs** (a paper on a partitioned collaborative selection strategy, MaOEA-PCS). It proposes a crossover and mutation operator based on dynamic games as the players' strategy update. I only saw a snippet (koreascience.or.kr), so check the full text.
- **Cho et al., IEEE Communications Surveys & Tutorials (2017), survey on multi-objective optimization.** It covers modeling with game theory and auction theory as well as solution techniques such as metaheuristics and hybrid metaheuristics.

## Adaptive operator selection (the problem your game would solve)

Your project is, in practice, a game-theoretic version of adaptive operator selection (AOS), so cite this literature as the baseline to beat:
- **Maturana, Fialho, Saubion, Schoenauer, Sebag**, work on adaptive operator selection (Compass and dynamic multi-armed bandits, CEC 2009; "Autonomous Search" chapter, 2012).
- **Thierens, "An adaptive pursuit strategy for allocating operator probabilities", GECCO 2005.**

Both appear in the reference list of arXiv:1409.1715. Implement Adaptive Pursuit or a simple probability-matching scheme as an extra reference algorithm, so your game is compared against something stronger than a fixed GA.

## Theory (Part B: modeling and justification)

- **Evolutionary game theory and replicator dynamics:** the replicator equation, due to Taylor and Jonker, was the first and most successful evolutionary game dynamic, and strategies that reproduce more efficiently displace weaker ones. This is from the arXiv:0911.1720 review (a good readable source). Also useful: Maynard Smith and Price's seminal work.
- **GA and game theory history:** a Springer chapter discusses game-playing automata, co-evolution of strategies, and a comparison of evolutionary game theory with the genetic algorithm.
- **Books (from my own knowledge, so verify editions):** Weibull, *Evolutionary Game Theory*; Sandholm, *Population Games and Evolutionary Dynamics*; Axelrod, *The Evolution of Cooperation*.

## Experiments and statistics (Parts E and F)

- **Derrac, García, Molina, Herrera, "A practical tutorial on the use of nonparametric statistical tests…", Swarm and Evolutionary Computation 1(1), 3–18, 2011.** It shows how to use nonparametric tests to compare evolutionary and swarm algorithms, using the CEC'2005 test problems as examples. It covers Wilcoxon and the multiple-comparison tests (Friedman and post-hoc), and it is the natural citation for your statistical section.
- **Carrasco, García, Rueda, Das, Herrera (2020), arXiv:2002.09227.** A critical review with practical guidelines on statistical tests for comparing swarm and evolutionary algorithms, illustrated on the CEC 2017 real-parameter competition. A more recent complement to Derrac.
- **Benchmarks (from my own knowledge):** TSPLIB (Reinelt, 1991) for TSP instances such as berlin52, eil51, st70, kroA100, and the CEC benchmark suites for continuous functions.
- **Broader context:** Dokeroglu et al., "A survey on pioneering metaheuristic algorithms between 2019 and 2024" (arXiv:2501.14769), for a recent overview of the field.

## Practical advice

1. **Pick one pairing and go deep.** GA or PSO with an EGT replicator over 3–4 operators gives you clear players (operators), strategies, payoffs (normalized fitness improvement per operator) and an update rule.
2. **Choose two problem families with different structure.** For example, Rastrigin and Rosenbrock (continuous) plus TSP (permutations). Operators for permutations (OX, PMX, 2-opt) differ from continuous ones, so this also gives you material for the "when it doesn't help" discussion.
3. **Plan the ablations early.** Include the base algorithm, the base algorithm with uniform random operator choice, an adaptive-pursuit baseline, and your game version. If the game beats only the plain baseline, a reviewer will notice.
4. **Log the strategy proportions every generation from the start.** Part F needs those curves, and they are painful to add afterwards.

I can help you draft the formalization (payoff normalization and the replicator update), or sketch the module layout.