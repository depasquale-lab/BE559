# Lecture 4.5: PLS, PCR, and Ridge Compared

**Lecture slides:** [PDF](slides/Lecture4.5.pdf) (Spring 2026)

**Reading:**

- [Hastie, Tibshirani, and Friedman](https://www.sas.upenn.edu/~fdiebold/NoHesitations/BookAdvanced.pdf): 3.4.1 (ridge, including the SVD view and degrees of freedom), 3.5.1 (PCR), 3.5.2 (PLS), 3.6 (comparison)

## Partial Least Squares (PLS)

**CCA** finds projections $z = U^T X$, $w = V^T Y$ that maximize $\text{corr}(z, w)$ — but the projections may have small variance in X and Y.

**PLS** fixes this: find $U, V$ such that $\text{Cov}(z, w)$ is large. This ensures the projections are both correlated *and* have high variance.

**PLS Algorithm:**

1. **z-score** X and center Y
2. **For** $m = 1, \ldots, P$: (initialize $X_m = X$, $Y_m = Y$)
   - **Step 2:** Compute weight $w^m = X_m^T Y_m$ — the $j$-th entry $w^m_j = \langle x_j^{(m)}, Y_m \rangle$ is the covariance of predictor $j$ with the (current) response. Predictors more correlated with $Y_m$ get larger weight.
   - **Step 3:** Compute score $z_m = X_m w^m$
   - **Step 4 (Regress Y):** $\hat{Y}_m = z_m \beta_m$ (fit $\beta_m$ by OLS)
   - **Step 5 (Regress X):** $\hat{X}_m = z_m V_m^T$ (fit $V_m$ by OLS)
   - **Deflate:** remove what $z_m$ explains: $X_{m+1} = X_m - \hat{X}_m$, $Y_{m+1} = Y_m - \hat{Y}_m$
3. $\hat{Y} = X \beta_{\text{PLS}}$ where $\beta_{\text{PLS}} = W^*\beta$ with $W^* = W(P^TW)^{-1}$ — the columns of $W$ are the weights $w^m$, the columns of $P$ are the X-loadings (the $V_m$ from step 5), and $\beta = (\beta_1,\ldots,\beta_P)^T$. The $W^*$ correction is needed because each $w^m$ is computed on the deflated $X_m$, not on the original $X$; naively summing $\sum_m w^m \beta_m$ would mis-map the coefficients back to the original predictor space.

![Matrix blocks showing X approximated by Z times V transpose, and Y approximated by Z times beta](figures/pls_matrices.png)

**Figure:** PLS writes both $X$ and $Y$ in terms of the same $P$ score columns. The first component is shaded.

## Ridge Regression in the Eigenbasis

Ridge regression: minimize $J = \frac{1}{2}\|Y - X\beta\|^2 + \frac{\lambda}{2}\|\beta\|^2$ (see [Lecture 2.2](https://depasquale-lab.github.io/BE559/lectures/Lecture2.2.html#regularization))

Solution: $\beta = (X^T X + \lambda I)^{-1} X^T Y$

Using SVD ($X = UDV^T$, where $d_j$ are singular values, $d_j^2 = $ eigenvalues of $X^T X$):

$$\hat{Y} = \sum_j u_j \underbrace{\frac{d_j^2}{d_j^2 + \lambda}}_{\text{shrinkage factor}} u_j^T Y$$

Each direction is shrunk by a factor $d_j^2/(d_j^2 + \lambda)$:
- Directions with **large** $d_j^2$ (high variance) → shrinkage factor near 1 (little regularization)
- Directions with **small** $d_j^2$ (low variance/noise) → shrinkage factor near 0 (strong regularization)

![Factor applied to each component by ridge and by PCR; ridge falls smoothly and PCR drops from one to zero](figures/ridge_vs_pcr.png)

**Figure:** How much each direction is kept, for example singular values that decrease from left to right. Ridge shrinks every direction, low-variance ones most. PCR keeps the first $M = 4$ directions fully and drops the rest.

## PCR vs. Ridge: Hard Truncation vs. Soft Shrinkage

Both PCR and Ridge work in the SVD basis of X (columns of U from $X = UDV^T$). The hat matrix for each method reveals the key difference:

$$\hat{y}_{\text{Ridge}} = \sum_{j=1}^{p} u_j \frac{d_j^2}{d_j^2 + \lambda} u_j^T y \quad \text{(soft shrinkage by a factor $< 1$ for every direction)}$$

$$\hat{y}_{\text{PCR}} = \sum_{j=1}^{M} u_j u_j^T y \quad \text{(top-M directions kept, rest dropped entirely)}$$

Ridge **soft-shrinks** every component, and shrinks the ones with the smallest variance $d_j^2$ the most. PCR **hard-truncates**: the first $M$ directions contribute fully, and the rest contribute nothing. Ridge is generally smoother.

## Effective Degrees of Freedom for Ridge

The effective degrees of freedom (analogous to the number of free parameters) is:

$$\text{df}(\lambda) = \sum_{j=1}^{p} \frac{d_j^2}{d_j^2 + \lambda}$$

This equals $p$ when $\lambda = 0$ (OLS) and decreases monotonically to 0 as $\lambda \to \infty$. It provides an interpretable measure of model complexity that can be used to compare Ridge with PCR (which uses $M$ degrees of freedom exactly).

## Comparison on Prostate Data (Cross-Validation)

| Method | Optimal complexity | CV Error |
|---|---|---|
| PCR | ~7 directions | ~0.6 |
| PLS | **~2 directions** | ~0.6 |
| Ridge | ~5 degrees of freedom | ~0.6 |

These values are approximate. PLS achieves comparable prediction error with far fewer components because it actively uses Y to find relevant directions in X.
