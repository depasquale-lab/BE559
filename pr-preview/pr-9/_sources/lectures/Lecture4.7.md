# Lecture 4.7: Expectation-Maximization

**Lecture slides:** [PDF](slides/Lecture4.7.pdf) (Spring 2026)

**Reading:**

- [Bishop](https://www.microsoft.com/en-us/research/wp-content/uploads/2006/01/Bishop-Pattern-Recognition-and-Machine-Learning-2006.pdf): 9.2.2 (EM for Gaussian mixtures), 9.3 and 9.4 (EM in general), 12.2.2 (EM for PCA), 13.2 and 13.3 (HMMs and linear dynamical systems)
- [Hastie, Tibshirani, and Friedman](https://www.sas.upenn.edu/~fdiebold/NoHesitations/BookAdvanced.pdf): 8.5 (the EM algorithm)

## The Problem

For models with latent variables, we want to maximize the **log-likelihood**:

$$\ln p(x \mid \theta) = \ln \int_z p(x, z \mid \theta)\, dz$$

The log is outside the integral (or sum), so it does not simplify, and for most models (e.g. GMM, Factor Analysis) setting the derivative to zero gives no closed-form solution for $\theta$. PPCA is an exception: it has the closed-form solution in [Lecture 4.6](https://depasquale-lab.github.io/BE559/lectures/Lecture4.6.html#maximum-likelihood-solution), but EM still helps when data are missing or $D$ is large.

## The Key Idea

Instead of maximizing $\ln p(x|\theta)$ directly, we repeatedly maximize a **lower bound** that is easier to work with. (Up to a term that does not depend on $\theta$, the bound is the function $Q$ below.)

**Complete data likelihood** $p(x, z | \theta)$ treats both observed $x$ and latent $z$ as known. Taking its expectation over the **posterior** $p(z|x, \theta^t)$:

$$Q(\theta, \theta^t) = \mathbb{E}_{p(z \mid x, \theta^t)}\!\left[\ln p(x, z \mid \theta)\right]$$

EM maximizes $Q$ instead. This is tractable because the expectation "concentrates" the sum over $z$ into scalar weights (responsibilities).

## The EM Algorithm

**Repeat until convergence:**

1. **Initialize** $\theta^1$
2. **E-step:** Compute the posterior $p(z \mid x, \theta^t)$ — our best guess about the latent variables given current parameters
3. **E-step (cont.):** Evaluate $Q(\theta, \theta^t) = \mathbb{E}_{p(z \mid x, \theta^t)}[\ln p(x, z \mid \theta)]$
4. **M-step:** Update $\theta^{t+1} = \arg\max_\theta Q(\theta, \theta^t)$

## Why EM Works: Guaranteed Improvement

The log-likelihood decomposes as:

$$\ln p(x \mid \theta) = \underbrace{Q(\theta, \theta^t)}_{\text{maximize in M-step}} + \underbrace{H(\theta, \theta^t)}_{\text{cross-entropy term}}$$

where $H(\theta, \theta^t) = -\mathbb{E}_{p(z\mid x,\theta^t)}[\ln p(z \mid x, \theta)]$ is a cross-entropy between the old posterior $p(z \mid x, \theta^t)$ and the new posterior $p(z \mid x, \theta)$ (it equals the posterior entropy only when $\theta = \theta^t$).

Change in log-likelihood from one EM iteration to the next:

$$\Delta \text{LL} = \underbrace{\Delta Q}_{\geq 0 \text{ (M-step maximizes }Q\text{)}} + \underbrace{\Delta H}_{\geq 0 \text{ (}=\text{KL}(p(z\mid x,\theta^t) \| p(z\mid x,\theta^{t+1})))} \geq 0$$

**EM is guaranteed to never decrease the log-likelihood.** It typically converges to a local maximum.

> Note: EM finds a *local* optimum, so initialization matters. Running multiple random restarts and keeping the best is good practice.

## EM for GMM

A GMM is a latent variable model. The latent variable $z_n$ is a 1-of-K binary vector: $z_{nk} \in \{0,1\}$, $\sum_k z_{nk} = 1$. Its joint model:

$$p(z_{nk} = 1) = \pi_k, \qquad p(x_n \mid z_{nk}=1) = \mathcal{N}(x_n \mid \mu_k, \Sigma_k)$$

$$p(x_n) = \sum_k p(z_{nk}=1)\,p(x_n \mid z_{nk}=1) = \sum_k \pi_k \mathcal{N}(x_n \mid \mu_k, \Sigma_k)$$

The log-likelihood $\sum_n \ln\!\left(\sum_k \pi_k \mathcal{N}(x_n \mid \mu_k, \Sigma_k)\right)$ cannot be maximized in closed form because the log-of-a-sum has no analytic solution. EM handles this by working with the complete-data likelihood $p(X, Z|\theta)$ instead.

For a Gaussian Mixture Model with $K$ components:

**E-step** — compute **responsibilities** $\gamma(z_{nk})$:

$$\gamma(z_{nk}) = p(z_{nk} = 1 \mid x_n) = \frac{\pi_k \mathcal{N}(x_n \mid \mu_k, \Sigma_k)}{\sum_{j=1}^{K} \pi_j \mathcal{N}(x_n \mid \mu_j, \Sigma_j)}$$

This is the posterior probability that data point $n$ came from cluster $k$.

**M-step** — update parameters using weighted statistics:

$$\mu_k^{\text{new}} = \frac{\sum_n \gamma(z_{nk})\, x_n}{\sum_n \gamma(z_{nk})}, \quad \Sigma_k^{\text{new}} = \frac{\sum_n \gamma(z_{nk})(x_n - \mu_k^{\text{new}})(x_n - \mu_k^{\text{new}})^T}{\sum_n \gamma(z_{nk})}, \quad \pi_k^{\text{new}} = \frac{1}{N}\sum_n \gamma(z_{nk})$$

![Three panels of two-cluster data showing Gaussian ellipses at the start, after a few iterations, and at convergence, and a fourth panel showing log-likelihood rising](figures/em_gmm.png)

**Figure:** EM for a two-component GMM on simulated data. Points are shaded by responsibility. The log-likelihood never decreases.

**Practical warning: GMM singularities.** The GMM log-likelihood is unbounded. If one component's mean $\mu_k$ collapses onto a single data point $x_n$, then $\mathcal{N}(x_n \mid \mu_k, \Sigma_k) \to \infty$ as $\sigma_k^2 \to 0$, driving the likelihood to infinity. This is not a useful solution — it overfits perfectly to one point and ignores the rest. In practice: (1) monitor for collapsed components during EM and reinitialize them, (2) use multiple random restarts and select the run with highest likelihood on held-out data, or (3) place a prior on $\Sigma_k$ (e.g., an inverse-Wishart prior, which prevents $\Sigma_k \to 0$).

## EM for PPCA

**E-step:** Compute the posterior over the latent variable given the observation. By Gaussian-Gaussian conjugacy:

$$p(z \mid x) = \mathcal{N}(z \mid M^{-1}W^T(x - \mu),\; \sigma^2 M^{-1}), \quad M = W^TW + \sigma^2 I$$

The posterior mean $\mathbb{E}[z \mid x] = M^{-1}W^T(x-\mu)$ is the latent coordinate used in the M-step. Note this is *not* simply $W^T(x-\mu)$ — the matrix $M^{-1}$ corrects for the fact that W need not be orthonormal.

**M-step:** Update W and $\sigma^2$ using the expected sufficient statistics from the E-step.

When $\sigma^2 \to 0$, $M \to W^TW$ and the posterior mean approaches $(W^TW)^{-1}W^T(x-\mu)$, recovering standard PCA projection.

## Extensions: Models Fit by EM

| Model | Latent variable | Transitions | Inference |
|---|---|---|---|
| GMM | Discrete, i.i.d. | None | EM (E-step = responsibilities) |
| PPCA | Continuous Gaussian, i.i.d. | None | EM or closed form |
| Factor Analysis | Continuous Gaussian, i.i.d. | None | EM (no closed form) |
| Hidden Markov Model (HMM) | Discrete, Markov | $p(z_n \mid z_{n-1})$ | EM (forward-backward algorithm) |
| Linear Dynamical System (LDS) | Continuous Gaussian, Markov | $z_n = Az_{n-1} + \varepsilon_n^z$ | EM + **Kalman smoother** |

The Kalman **filter** is the continuous-latent-variable analog of the HMM **forward** algorithm; the full E-step for an LDS requires the Kalman **smoother** (RTS smoother), which is the analog of forward-backward. The state-space model is $z_n = A z_{n-1} + \varepsilon_n^z$ and $x_n = C z_n + \varepsilon_n^x$, where $\varepsilon_n^z$ and $\varepsilon_n^x$ are independent Gaussian process and observation noise.

![Two graphs: independent latent nodes each pointing to an observation, and latent nodes joined in a chain](figures/latent_graphs.png)

**Figure:** Left: each latent $z_n$ is drawn independently. Right: each $z_n$ depends on $z_{n-1}$ (orange), which suits data ordered in time. Shaded nodes are observed.
