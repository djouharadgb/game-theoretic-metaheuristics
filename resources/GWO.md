# Grey Wolf Optimizer (GWO)

## The big idea

GWO is an optimisation algorithm inspired by how grey wolves hunt in packs. Instead of one searcher feeling its way down a hill, you have a **pack of searchers**, and the three best ones guide everyone else toward the target.

In wolf terms, the "prey" is the best solution, which you don't know in advance. The wolves can't see it, but they can tell who is currently closest.

## The pack hierarchy

Each wolf is one candidate solution. After scoring every wolf with the objective function, you rank them:

| Role | Who | Job |
|---|---|---|
| **Alpha (α)** | Best solution so far | Leads |
| **Beta (β)** | Second best | Backs up the alpha |
| **Delta (δ)** | Third best | Supports the others |
| **Omega (ω)** | Everyone else | Follow the top three |

The key point is that the omegas don't know where the prey is. They only know where the alpha, beta, and delta are, and they move toward a blend of those three positions.

## How it works, step by step

1. **Create a random pack.** Scatter, say, 20 wolves randomly across the search space.
2. **Score every wolf** with your objective function.
3. **Pick α, β, δ.** These are the three best wolves.
4. **Move every wolf** based on where α, β, and δ are (details below).
5. **Repeat** steps 2 to 4 for many iterations.
6. **Return the alpha** at the end as your answer.

## How a wolf moves

For each wolf, the algorithm asks: "If I followed only the alpha, where would I go? Only the beta? Only the delta?" Then it averages those three answers.

For one leader (say the alpha):

- **Distance to the leader:** `D = |C · X_alpha − X|`
- **Proposed new position:** `X1 = X_alpha − A · D`

Do the same with beta (giving X2) and delta (giving X3). The wolf's new position is just the average:

**`X_new = (X1 + X2 + X3) / 3`**

## The two random helpers: A and C

These add the randomness that makes the search work.

- **`A = 2a · r1 − a`**, where `r1` is a random number between 0 and 1.
- **`C = 2 · r2`**, where `r2` is a random number between 0 and 1.
- **`a`** starts at 2 and shrinks steadily to 0 over the run.

**What A does** is control whether wolves explore or close in:

- When **|A| > 1**, the wolf is pushed *away* from the leader. This is **exploration**, searching new areas.
- When **|A| < 1**, the wolf moves *toward* the leader. This is **exploitation**, zooming in on a promising area.

Because `a` shrinks over time, the pack starts out spreading and searching widely, then gradually tightens around the best region. It's like wolves first fanning out across a field, then closing in on the prey.

**What C does** is randomly exaggerate or downplay the leader's influence (a value from 0 to 2). This stops the pack from becoming predictable and helps it avoid getting stuck.

## Tiny example

Suppose you're minimising f(x) = x² (the best answer is x = 0) with a few wolves at x = 8, 3, 5, −2, and 10.

- Scores: 64, 9, 25, 4, 100
- Alpha = −2, Beta = 3, Delta = 5
- The wolves at 8 and 10 (omegas) get pulled toward a blend of −2, 3, and 5, so they jump to somewhere much closer to 0.
- Over many iterations the whole pack converges near 0.

## Pseudocode

```
initialise pack randomly
for each iteration:
    evaluate all wolves
    set alpha, beta, delta = three best wolves
    decrease a from 2 toward 0
    for each wolf:
        for each leader (alpha, beta, delta):
            compute A and C (random)
            compute D and a proposed position
        new position = average of the 3 proposals
return alpha
```

## Strengths and weaknesses

**Pros**
- Very simple, with few settings to tune (basically pack size and number of iterations)
- Good balance of exploring and refining
- Works on problems where you can't compute gradients

**Cons**
- Can get stuck in a local optimum on tricky problems
- Tends to be biased toward the centre of the search space on some benchmark functions
- Slower than gradient-based methods when gradients are available

## One-line summary

GWO keeps a pack of candidate solutions, lets the three best guide the rest, and gradually shifts from wide searching to precise closing in as the run progresses.
