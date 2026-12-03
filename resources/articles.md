## References and Their Contributions to the Proposed Approach

**[1] Mirjalili, S., Mirjalili, S. M., & Lewis, A. (2014). "Grey Wolf Optimizer." Advances in Engineering Software, 69, 46–61. https://doi.org/10.1016/j.advengsoft.2013.12.007**

This paper introduces the original Grey Wolf Optimizer (GWO), inspired by the leadership hierarchy and hunting behavior of grey wolves. It presents the Alpha, Beta, Delta, and Omega hierarchy, as well as the mathematical equations governing wolf movements and the exploration-exploitation mechanism. It serves as the foundation of our proposed algorithm, since we retain the original GWO structure and modify the way Omega wolves select their search behaviors.

**[2] Maynard Smith, J., & Parker, G. A. (1976). "The Logic of Asymmetric Contests." Animal Behaviour, 24(1), 159–175. https://doi.org/10.1016/S0003-3472(76)80110-8**

This paper provides a theoretical foundation for the Hawk-Dove game by studying competing behavioral strategies and their associated costs and benefits. It introduces the concept of evolutionarily stable strategies and explains how populations can reach a balance between alternative behaviors. In our approach, this game is adapted to represent exploration (Hawk) and exploitation (Dove), providing the theoretical basis for regulating the behavior of Omega wolves.

**[3] Taylor, P. D., & Jonker, L. B. (1978). "Evolutionarily Stable Strategies and Game Dynamics." Mathematical Biosciences, 40, 145–156. https://doi.org/10.1016/0025-5564(78)90077-9**

This paper develops mathematical models describing how the proportions of different strategies evolve according to their relative success. It provides the theoretical foundation for replicator dynamics, which explain how successful strategies become more prevalent within a population. We use this concept to dynamically update the proportion of Hawk and Dove strategies according to their expected payoffs, allowing the exploration-exploitation balance to evolve throughout the optimization process.

**[4] Dras, J., & Pilszczek, P. (2026). "Hawk-Dove Dynamics in Continuous Spaces: Escaping Local Optima via Game-Theoretic Swarm Regulation." Proceedings of the 31st International Conference on Information Society and University Studies (IVUS 2026), CEUR Workshop Proceedings, Vol. 4317. https://ceur-ws.org/Vol-4317/paper4.pdf**

This paper is the most directly related reference to our work. It investigates the integration of Hawk-Dove game dynamics into metaheuristic optimization algorithms, including Grey Wolf Optimizer. It introduces different behavioral mechanisms for Hawk agents, notably Scout-based exploration and Alpha-Noise, while Dove agents retain standard GWO movements. This work inspires our distinction between exploratory and exploitative movements. However, our proposed approach extends this idea by introducing an adaptive resource value based on optimization progress and using replicator dynamics to regulate the Hawk proportion over successive iterations.

**[5] Mirjalili, S., & Lewis, A. (2016). "Binary Grey Wolf Optimization Approaches for Feature Selection." Neurocomputing, 172, 371–381. https://doi.org/10.1016/j.neucom.2015.06.083**

This paper introduces binary versions of the Grey Wolf Optimizer for feature-selection problems. It presents methods for transforming continuous GWO position updates into binary solutions, including the use of sigmoid transfer functions and stochastic thresholding. It provides the foundation for our planned discrete extension, allowing GWO-AHD to address binary optimization problems while retaining its game-theoretic strategy-selection mechanism.