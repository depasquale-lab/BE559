# Lecture 4.6: Probabilistic PCA and Factor Analysis

**Lecture slides:** [PDF](slides/Lecture4.6.pdf) (Spring 2026)

**Reading:**

- [Bishop](https://www.microsoft.com/en-us/research/wp-content/uploads/2006/01/Bishop-Pattern-Recognition-and-Machine-Learning-2006.pdf): 12.2 (probabilistic PCA), 12.2.1 (maximum likelihood), 12.2.4 (factor analysis)
- [Hastie, Tibshirani, and Friedman](https://www.sas.upenn.edu/~fdiebold/NoHesitations/BookAdvanced.pdf): 14.7.1 (latent variables and factor analysis)

## From PCA to a Generative Model

PCA maps X → Z. But this suggests there is a **continuous latent variable Z** that *generates* X. What is that model?

Compare to GMM (Module 3): GMM assumed a **discrete** latent variable (cluster). PPCA assumes a **continuous** Gaussian latent variable.

## PPCA Model

**Generative story:** $z \to x$

$$p(z) = \mathcal{N}(z \mid 0, I) \quad \text{[prior: latent variable is standard Gaussian]}$$

$$p(x \mid z) = \mathcal{N}(x \mid Wz + \mu, \sigma^2 I) \quad \text{[likelihood: x is a noisy linear function of z]}$$

Here:
- $W$ is a $D \times P$ matrix ("loading matrix") — maps latent space to observed space
- $\mu$ is the mean of the observed data
- $\sigma^2$ is isotropic noise variance

## Marginal Distribution

Since both $p(z)$ and $p(x|z)$ are Gaussian, their product integrates to another Gaussian:

$$p(x) = \int_z p(z)\, p(x \mid z)\, dz = \mathcal{N}(x \mid \mu, C)$$

where:

$$\boxed{C = WW^T + \sigma^2 I}$$

**Interpretation:** The data covariance is decomposed into:
- $WW^T$ — low-rank structure captured by the latent dimensions (same as PCA)
- $\sigma^2 I$ — isotropic noise in all dimensions

![Three panels: a Gaussian over z with one value marked, that value mapped onto a line with circular noise, and the resulting elongated cloud of points](figures/ppca_generative.png)

**Figure:** How PPCA generates two-dimensional data from a one-dimensional $z$ (simulated). Draw $z$, map it to a point on the line $Wz + \mu$, and add noise that is equal in all directions. Repeating this gives a Gaussian with covariance $WW^T + \sigma^2 I$. In factor analysis, the noise circles in the middle panel become ellipses aligned with the axes.

## Maximum Likelihood Solution

Maximize $\ln p(x \mid W, \mu, \sigma^2)$ with respect to parameters:

$$\ln p(x \mid W, \mu, \sigma^2) = -\frac{ND}{2}\ln(2\pi) - \frac{N}{2}\ln|C| - \frac{1}{2}\sum_n (x_n - \mu)^T C^{-1}(x_n - \mu)$$

Setting derivatives to zero gives closed-form solutions:

$$W_{\text{ML}} = U_m (\Lambda_m - \sigma^2 I)^{1/2} R$$

where $U_m$ is the $D \times P$ matrix of the **P largest eigenvectors** of $\text{Cov}(X)$, $\Lambda_m$ contains the corresponding eigenvalues, and $R$ is an arbitrary orthogonal rotation matrix. The PCA subspace is recovered for any $\sigma^2$ (the *column space* of $W$ always equals the span of the top $P$ eigenvectors); the individual PCA directions are only recovered when $R = I$, since $R$ remains arbitrary regardless of $\sigma^2$.

**Why R is arbitrary (rotation ambiguity):** Replacing $W$ with $WR$ (any orthogonal $R$) leaves the marginal $p(x) = \mathcal{N}(x \mid \mu, WW^T + \sigma^2 I)$ unchanged, because $(WR)(WR)^T = WW^T$. The data cannot distinguish among the infinitely many rotations of the latent space. PPCA leaves the rotation within the subspace undefined. PCA does not: it orders its directions by variance, so each one is fixed up to a sign (when the eigenvalues are distinct). Factor Analysis has the same ambiguity as PPCA, and it is usually resolved afterward with a **varimax rotation**: choose $R$ to maximize the variance of the squared loadings, encouraging each observed variable to load heavily on as few factors as possible (sparse, interpretable factors).

$$\sigma^2_{\text{ML}} = \frac{1}{D-P} \sum_{i=P+1}^{D} \lambda_i$$

The noise variance equals the **average variance of the discarded dimensions** — a principled way to set $\sigma^2$.

## PPCA vs. PCA

| | PCA | PPCA |
|---|---|---|
| Type | Algorithmic | Probabilistic |
| Objective | Maximize variance | Maximize likelihood |
| Noise model | None | Isotropic $\sigma^2 I$ |
| Solution | Eigenvectors of $S$ | Same subspace, up to scaling and rotation |
| Missing data | Hard (requires complete cases) | Can handle (via EM — see below) |
| Model selection | Scree plot | Model comparison (likelihood) |

## PPCA and Missing Data

A key advantage of the probabilistic framing is graceful handling of missing observations. Suppose data point $x_n$ has some dimensions observed ($x_n^{obs}$) and some missing ($x_n^{mis}$). The E-step only requires the posterior $p(z_n \mid x_n^{obs})$, which is obtained by marginalizing over the missing dimensions:

$$p(z_n \mid x_n^{obs}) = \mathcal{N}(z_n \mid M_{obs}^{-1} W_{obs}^T (x_n^{obs} - \mu_{obs}),\; \sigma^2 M_{obs}^{-1})$$

where $W_{obs}$ and $\mu_{obs}$ are the rows of $W$ and $\mu$ corresponding to observed dimensions, and $M_{obs} = W_{obs}^T W_{obs} + \sigma^2 I$. After inferring $z_n$, missing values can be imputed as $\hat{x}_n^{mis} = W_{mis}\,\mathbb{E}[z_n \mid x_n^{obs}] + \mu_{mis}$. Plain PCA has no equivalent — it requires all dimensions to be present to compute the projection.

## Factor Analysis

Factor Analysis is identical to PPCA **except** the noise covariance is **diagonal but non-isotropic**:

$$p(x \mid z) = \mathcal{N}(x \mid \mu + Wz, \Psi) \quad \text{where } \Psi = \text{diag}(\psi_1, \ldots, \psi_D)$$

Each observed variable $x_i$ has its own noise level $\psi_i$. This is more flexible than PPCA but has no closed-form maximum likelihood solution. It has to be fit iteratively, and the usual choice is the **EM algorithm** (Lecture 4.7).

**FA E-step:** Because $\Psi$ is not isotropic, $W$ and $\Psi$ have to be estimated together. The E-step computes the posterior over latent variables:

$$p(z \mid x) = \mathcal{N}(z \mid G\,W^T \Psi^{-1}(x - \mu),\; G), \quad G = \left(I + W^T \Psi^{-1} W\right)^{-1}$$

Compare to the PPCA posterior: the role of $\sigma^2 I$ is replaced by the full diagonal $\Psi$, and the precision-weighted term $W^T\Psi^{-1}$ up-weights predictors that have low noise. The M-step then updates $W$ and $\Psi$ using the expected sufficient statistics $\mathbb{E}[z|x]$ and $\mathbb{E}[zz^T|x]$ from the E-step.

**When to use FA over PPCA:** When different observed features have very different noise levels (e.g., mixed physiological signals measured at different scales).
