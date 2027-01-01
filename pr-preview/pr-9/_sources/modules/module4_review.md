# Module 4 Review Questions

Use these to check your understanding of Lectures 4.1–4.7.

## Q1. Variance Explained

PCA produces eigenvalues $\lambda_1 \geq \lambda_2 \geq \cdots$ that you can visualize as a scree plot (eigenvalues vs. PC index) or as the cumulative proportion of variance explained (PVE). On the decathlon data in HW4.1, PC1 alone captured ~30% of the total variance across 10 events.

(a) What does an elbow in the scree / cumulative-PVE plot indicate about the structure of the data?

(b) What does it tell you about the *events* that a single linear combination of 10 of them captures 30% of the variance?

(c) The smallest-eigenvalue PCs are still valid eigenvectors of the covariance matrix. Why are their loadings unreliable to interpret?

## Q2. PCA Loadings

The entries of the first eigenvector — the *loadings* — describe how each feature contributes to PC1.

(a) What do the sign and the magnitude of a loading tell you?

(b) PC1 captures dominant data structure, while the smallest-eigenvalue PCs have nearly-degenerate eigenvalues. Why does this make PC1 substantially more interpretable than the last PCs?

## Q3. LDA vs. PCA

PCA maximizes variance in $X$, ignoring class labels. LDA explicitly uses class labels and finds directions that separate classes.

(a) Why does PCA's objective fail to produce class-separating projections, even when the classes are well-separated in the original feature space?

(b) LDA maximizes $J(W) = \text{Tr}\big((W^T S_W W)^{-1}(W^T S_B W)\big)$. What two quantities is this trading off?

(c) Why can a $K$-class problem have at most $K-1$ useful LDA directions?

## Q4. PCR vs. PLS

In HW4.3, the response $y$ was constructed from PC2 of $X$ — the *second*-largest-variance direction. PCR with 1 component achieved $R^2 \approx 0$; PLS with 1 component achieved $R^2 \approx 0.62$.

(a) PCR with 1 component projects onto PC1, the highest-variance direction of $X$. Why did that fail to predict $y$ here?

(b) PLS maximizes $\text{Cov}(Xw, y)$ instead of $\text{Var}(Xw)$ alone. What does the extra factor let PLS find that PCR cannot?

(c) Describe a scenario in which PCR and PLS would give essentially the same prediction performance.

## Q5. PCR vs. Ridge

In the SVD basis of $X = U S V^T$ (with singular values $d_1 \geq d_2 \geq \cdots \geq d_p$), both regression methods can be written as a sum of contributions from each principal direction $j$:

- **PCR** weights direction $j$ by 1 if $j \leq M$ and by 0 otherwise.
- **Ridge** weights direction $j$ by $d_j^2 / (d_j^2 + \lambda)$.

(a) Evaluate Ridge's weight in two limits: a high-variance direction ($d_j^2 \gg \lambda$) and a low-variance direction ($d_j^2 \ll \lambda$). What number does each approach?

(b) Using (a), describe in one sentence the qualitative difference between PCR and Ridge.

(c) To compare Ridge and PCR head-to-head, we need a complexity measure that means the same thing for both methods. For PCR, the natural measure is $M$ — the integer number of components kept. The candidate measure for Ridge is the effective degrees of freedom $\text{df}(\lambda) = \sum_j d_j^2 / (d_j^2 + \lambda)$. Apply this same formula to a PCR fit with $M$ components: what does it evaluate to? Use your answer to explain why $\text{df}$ is the right common axis for comparing the two methods.

## Q6. Why PPCA Can Be Cross-Validated

Standard (algorithmic) PCA gives no probability density over the data — only a projection and a reconstruction error. PPCA, by contrast, defines an explicit generative model $p(x) = \mathcal{N}(x \mid \mu,\, WW^T + \sigma^2 I)$.

In HW4.4 you used cross-validated held-out log-likelihood to choose the latent dimension $P$. Why does this procedure work for PPCA but not for standard PCA?

## Q7. PPCA vs. FA: Why Noise Models Matter

PPCA assumes isotropic noise ($\sigma^2 I$); FA assumes diagonal but heterogeneous noise ($\Psi = \text{diag}(\psi_1, \ldots, \psi_D)$). In HW4.4, on data where one feature was much noisier than another, PPCA failed in two related ways:

1. Its recovered $W$ pointed away from the true latent direction $[1,1]^T$, toward the noisier feature.
2. Its cross-validated log-likelihood did not peak cleanly with $P$, while FA's did.

(a) What property of PPCA's isotropic noise model causes both failures?

(b) Why does FA's diagonal $\Psi$ fix both?

## Q8. EM

EM is the standard algorithm for maximum-likelihood fitting of latent-variable models when maximizing the likelihood $p(x) = \int p(x,z)\, dz$ directly has no closed-form solution.

In one sentence each: what does the E-step compute, and what does the M-step do with it?
