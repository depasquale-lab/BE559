# Lecture 4.4: LDA Solution and Dimensionality Reduction for Regression

**Lecture slides:** [PDF](slides/Lecture4.4.pdf) (Spring 2026)

**Reading:**

- [Bishop](https://www.microsoft.com/en-us/research/wp-content/uploads/2006/01/Bishop-Pattern-Recognition-and-Machine-Learning-2006.pdf): 4.1.6 (Fisher's discriminant for multiple classes)
- [Hastie, Tibshirani, and Friedman](https://www.sas.upenn.edu/~fdiebold/NoHesitations/BookAdvanced.pdf): 4.3.3 (reduced-rank LDA), 3.5.1 (principal components regression), 3.7 (CCA)

## LDA Solution

Maximizing $J(W)$ gives a generalized eigenvalue problem:

$$S_B W = \lambda S_W W \implies S_W^{-1} S_B W = \lambda W$$

$$\boxed{W = \text{eigenvectors}\!\left(S_W^{-1} S_B\right)}$$

**Key constraint — rank of $S_B$:**  
$S_B$ is constructed from $K$ class means around the grand mean: it has rank at most $K-1$. This means there are at most **$K-1$ meaningful discriminant directions**.

> Example: With 3 classes and 10 features, LDA can reduce to at most 2D.

If the classes are Gaussian with the same covariance, this reduction loses nothing: the $K-1$ directions keep all the information that separates the classes. Otherwise it is still useful, but some class information can be lost.

**Practical issue — when $S_W$ is singular:** If $D > N$ (more features than samples, common in genomics/neuroimaging), $S_W$ is rank-deficient and cannot be inverted. The standard fix is to first reduce with PCA to at most $N-K$ dimensions (since $\text{rank}(S_W) \leq N-K$), then apply LDA on the PC scores. This lets $S_W$ be inverted, at a cost: PCA ignores the class labels, so the directions it discards may have helped separate the classes. Another common fix is to regularize, replacing $S_W$ with $S_W + \epsilon I$.

🚩 **Common mistake:** using `np.linalg.eigh` on $S_W^{-1}S_B$. `eigh` assumes a symmetric matrix, and this product is generally not symmetric, so the answer is wrong without any error. Use `np.linalg.eig` and sort the results yourself, or use `scipy.linalg.eigh(S_B, S_W)`, which solves the generalized problem directly.

## Dimensionality Reduction + Regression

With collinear predictors (e.g., prostate data), OLS regression is unstable. We can first reduce dimensions, then regress.

**The landscape of related methods:**

| Method | What it finds |
|---|---|
| PCA | Directions of maximum variance in X |
| PCR | PCA on X, then OLS on PCs to predict Y |
| PLS | Directions that maximize **covariance** between X and Y |
| CCA | Directions that maximize **correlation** between projections of X and Y (ignores variance of projections) |
| Ridge | Shrinks OLS coefficients toward zero (regularization) |

## Canonical Correlation Analysis (CCA)

CCA finds paired projection vectors $u \in \mathbb{R}^D$ and $v \in \mathbb{R}^Q$ that maximize the **correlation** between the scalar projections $z = u^T x$ and $w = v^T y$:

$$\max_{u,v} \; \text{corr}(u^T x,\, v^T y) = \frac{u^T \Sigma_{XY} v}{\sqrt{u^T \Sigma_{XX} u \cdot v^T \Sigma_{YY} v}}$$

The solution reduces to a generalized eigenvalue problem involving the cross-covariance $\Sigma_{XY}$. Multiple pairs (canonical variates) can be extracted, each uncorrelated with the previous ones.

**CCA vs. PLS:** CCA normalizes by the variance of each projection, so it finds directions that are *maximally correlated* even if those projections explain little variance in X or Y. PLS maximizes *covariance* (correlation × the standard deviations of both projections), so its directions are both correlated and high-variance. PLS is usually preferred for regression; CCA is preferred when you want to characterize the shared structure between two measurement modalities (e.g., brain activity and behavior) regardless of their individual variances.

## Principal Components Regression (PCR)

1. Run PCA on X to get Z (scores, N×P)
2. Run OLS: $Y \approx Z\beta$
3. Choose P by cross-validation

**Example (baseball):** Two correlated predictors — arm length and pitcher height — both relate to "size" (PC1). PC1 predicts strikeouts and hits batted, without collinearity issues.

![Left, arm length against height with PC1 along the trend; right, strikeouts against PC1 score with a fitted line](figures/pitcher_size.png)

**Figure:** Simulated pitchers. Left: height and arm length carry nearly the same information, summarized by PC1. Right: PC1 alone is used to predict strikeouts.
