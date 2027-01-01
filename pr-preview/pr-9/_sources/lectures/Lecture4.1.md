# Lecture 4.1: Introduction to Dimensionality Reduction

**Lecture slides:** [PDF](slides/Lecture4.1.pdf) (Spring 2026)

**Reading:**

- [Bishop](https://www.microsoft.com/en-us/research/wp-content/uploads/2006/01/Bishop-Pattern-Recognition-and-Machine-Learning-2006.pdf): 9.2 (Gaussian mixtures, for review), 12.1 (PCA)
- [Hastie, Tibshirani, and Friedman](https://www.sas.upenn.edu/~fdiebold/NoHesitations/BookAdvanced.pdf): 14.5.1 (principal components)

## Why Reduce Dimensions?

High-dimensional data is common in biomedical engineering (e.g., MNIST digit images: 28×28 = 784 dimensions). We believe such data often lies on or near a low-dimensional *manifold* — it can be described much more simply.

**Reason 1: Data Visualization**  
Reduce D-dimensional data to 2D or 3D for plotting. For example, t-SNE maps 784-dimensional MNIST images to 2D, revealing clear digit clusters.

**Reason 2: Remove Collinearity (and Noise)**  
In the prostate cancer dataset (Module 2), predictors (e.g., cancer volume and capsular penetration) are correlated with each other. Regressing on collinear predictors is unstable. Projecting to uncorrelated components yields more robust prediction.

**Reason 3: Model Simplification**  
In neuroscience, many neurons may encode a smaller number of underlying variables (e.g., an insect's velocity direction encodes N/S/E/W from 4 sensors). Dimensionality reduction reveals the lower-dimensional structure of the computation.

## Latent Variable Models — Revisited

In Module 3 (clustering) we introduced **latent variables**: hidden quantities that aren't directly observed but whose existence we infer from data. Example: a baby's mood can't be measured directly, but we build a model to infer it from observable behaviors.

Module 3 used **discrete** latent variables (cluster assignments):

- **k-means**: hard assignment of each point to a cluster
- **GMM (Gaussian Mixture Model)**: soft probabilistic assignment

**GMM review:**

$$p(x) = \sum_{k=1}^{K} \pi_k \, \mathcal{N}(x \mid \mu_k, \Sigma_k)$$

- *Inference*: identify which class each point came from
- *Learning*: estimate parameters $(\pi, \mu, \Sigma)$

Module 4 extends this to **continuous** latent variables.

![Two-by-two grid: classification, clustering, regression, and dimensionality reduction](figures/model_grid.png)

**Figure:** Four kinds of model in this course (simulated data). Supervised models are given the answer (a class or a $y$) for each training point. Unsupervised models are given only $x$. The answer or latent variable is discrete in the top row and continuous in the bottom row.

## Principal Components Analysis: Intuition

PCA finds a mapping from D-dimensional data $\{x_n\}$ to a P-dimensional representation $\{\tilde{x}_n\}$, where $P < D$.

**Geometric intuition:** Draw the tightest ellipse around your data — the long axis of the ellipse is the direction that captures the most variance. PCA finds this direction (and successively orthogonal directions of decreasing variance).

Formally: **PCA maximizes the variance of the projected data.**

![Correlated two-dimensional data with an ellipse and two perpendicular arrows along its long and short axes](figures/pca_ellipse.png)

**Figure:** Simulated 2-D data with its covariance ellipse. PC1 points along the long axis, the direction of greatest variance. PC2 is perpendicular to it.
