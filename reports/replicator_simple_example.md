# Building the matrix, step by step

## 1. The starting point: only three numbers

In that example I assumed the three strategies had these payoffs:

- h(s₁) = 0.9
- h(s₂) = 0.5
- h(s₃) = 0.4

Everything else in the matrix is built from these three numbers using the formulas of Eq. 2.

## 2. The diagonal: copy the payoffs

The diagonal entries are the payoffs themselves:

- H₁₁ = h(s₁) = **0.9**
- H₂₂ = h(s₂) = **0.5**
- H₃₃ = h(s₃) = **0.4**

## 3. The off-diagonal entries: averages

The paper defines them as averages of the payoffs of the strategies involved.

**H₁₂ (strategies 1 and 2):** average of h(s₁) and h(s₂)

H₁₂ = (0.9 + 0.5) / 2 = 1.4 / 2 = **0.7**

**H₂₃ (strategies 2 and 3):** average of h(s₂) and h(s₃)

H₂₃ = (0.5 + 0.4) / 2 = 0.9 / 2 = **0.45**

**H₁₃ (strategies 1, 2 and 3):** the paper uses the average of all three here

H₁₃ = (0.9 + 0.5 + 0.4) / 3 = 1.8 / 3 = **0.6**

## 4. Symmetry: copy across the diagonal

The matrix is symmetric, so H₂₁ = H₁₂, H₃₂ = H₂₃, and H₃₁ = H₁₃.

## 5. Putting it into the grid

Rows and columns are numbered 1, 2, 3:

| | col 1 | col 2 | col 3 |
|---|---|---|---|
| **row 1** | H₁₁ = 0.9 | H₁₂ = 0.7 | H₁₃ = 0.6 |
| **row 2** | H₂₁ = 0.7 | H₂₂ = 0.5 | H₂₃ = 0.45 |
| **row 3** | H₃₁ = 0.6 | H₃₂ = 0.45 | H₃₃ = 0.4 |

That is the matrix **H = [[0.9, 0.7, 0.6], [0.7, 0.5, 0.45], [0.6, 0.45, 0.4]]**.

## 6. The next calculation: Hy

Now we use H with y = (⅓, ⅓, ⅓). For each row, multiply each entry by the matching y value and add:

- Row 1: ⅓·0.9 + ⅓·0.7 + ⅓·0.6 = 2.2/3 = **0.733**
- Row 2: ⅓·0.7 + ⅓·0.5 + ⅓·0.45 = 1.65/3 = **0.550**
- Row 3: ⅓·0.6 + ⅓·0.45 + ⅓·0.4 = 1.45/3 = **0.483**

So Hy = (0.733, 0.550, 0.483). This is the payoff of each strategy against the current mix.

## 7. The population average yᵀHy

Multiply each of those three results by its y value and add:

yᵀHy = ⅓·0.733 + ⅓·0.550 + ⅓·0.483 = 1.767/3 = **0.589**

## 8. The update

Compare each strategy to the average, then apply the Euler step:

| Strategy | Hₘy | minus average 0.589 | new y = ⅓ + ⅓·(difference) |
|---|---|---|---|
| 1 | 0.733 | +0.144 | 0.381 |
| 2 | 0.550 | −0.039 | 0.320 |
| 3 | 0.483 | −0.106 | 0.298 |

Strategy 1 was above average, so its share grows. Strategies 2 and 3 were below, so their shares shrink. The new y sums to 1.

## Summary

1. Start with three payoffs: 0.9, 0.5, 0.4.
2. Put them on the diagonal.
3. Fill the other cells with averages of the payoffs involved.
4. Mirror across the diagonal.
5. Multiply by y to get each strategy's payoff against the current mix.
6. Compare with the average and update y.

If one of these steps is still unclear, tell me which one and I'll redo it with different numbers.