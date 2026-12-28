# Module 4: Dimensionality reduction

```{note}
Lecture notes and homework are listed in the sidebar and below.
```

This module covers **unsupervised learning for continuous latent variables**. In Module 3 (clustering), the latent variable was a discrete class label. Here we ask: can we find a low-dimensional *continuous* representation of high-dimensional data that captures its essential structure?

## Where this fits in the course

The four core ML problem types are:

|  | Supervised | Unsupervised |
|---|---|---|
| **Discrete output** | Classification (Module 3) | Clustering (Module 3) |
| **Continuous output** | Regression (Module 2) | **Dimensionality Reduction (Module 4)** |

Dimensionality reduction connects all of these. PCA features can be fed into regression (PCR) or used to improve classification. LDA performs supervised dimensionality reduction directly aimed at classification.

## Topics

- Linear algebra review
- PCA, higher-dimensional LDA
- PLS, PCR, Ridge
- Factor analysis

```{tableofcontents}
```

## Summary of key formulas

| Concept | Formula |
|---|---|
| Sample covariance | $S = \frac{1}{N}\sum_n (x_n - \bar{x})(x_n - \bar{x})^T$ |
| PCA — 1st PC | $Su_1 = \lambda_1 u_1$ |
| PCA — projection | $Y = U^T X$ |
| LDA — Fisher criterion | $J(W) = \text{Tr}\!\left((W^T S_W W)^{-1}(W^T S_B W)\right)$ |
| LDA — solution | $W = \text{eigenvectors}(S_W^{-1}S_B)$ |
| LDA — max directions | $K - 1$ (K = number of classes) |
| PPCA — covariance | $C = WW^T + \sigma^2 I$ |
| PPCA — noise estimate | $\sigma^2_{\text{ML}} = \frac{1}{D-P}\sum_{i=P+1}^D \lambda_i$ |
| Ridge — shrinkage | $\hat{Y} = \sum_j u_j \frac{d_j^2}{d_j^2+\lambda} u_j^T Y$ |
| Ridge — eff. dof | $\text{df}(\lambda) = \sum_j d_j^2/(d_j^2+\lambda)$ |
| EM — Q function | $Q(\theta, \theta^t) = \mathbb{E}_{p(z\|x,\theta^t)}[\ln p(x,z\|\theta)]$ |
| GMM — responsibilities | $\gamma(z_{nk}) = \pi_k\mathcal{N}(x_n\|\mu_k,\Sigma_k) / \sum_j \pi_j\mathcal{N}(x_n\|\mu_j,\Sigma_j)$ |

## How the methods connect

```text
PCA (unsupervised, max variance in X)
  │
  ├── + class labels ──────────────────────→ LDA (supervised, max class separation)
  │
  ├── + regression target Y ──────────────→ PCR (reduce X, then regress on Y)
  │
  ├── + joint structure of X and Y ───────→ PLS / CCA
  │
  ├── + probabilistic model ─────────────→ PPCA (isotropic noise)
  │                                           │
  │                                           └── + per-feature noise ──→ Factor Analysis
  │
  └── + EM algorithm ──────────────────────→ can handle missing data, Factor Analysis,
                                              and extends to HMMs, Kalman filters
```
