# Lecture 4.3: Linear Discriminant Analysis

**Lecture slides:** [PDF](slides/Lecture4.3.pdf) (Spring 2026)

**Reading:**

- [Bishop](https://www.microsoft.com/en-us/research/wp-content/uploads/2006/01/Bishop-Pattern-Recognition-and-Machine-Learning-2006.pdf): 4.1.4 (Fisher's linear discriminant), 4.1.6 (multiple classes)
- [Hastie, Tibshirani, and Friedman](https://www.sas.upenn.edu/~fdiebold/NoHesitations/BookAdvanced.pdf): 4.3.3 (reduced-rank LDA)

## Motivation

Suppose your data X has class labels. PCA ignores those labels. **LDA** asks: *find a low-dimensional projection that best separates the classes.*

Formally: project X (D×N) to Y (P×N) via $Y = W^T X$, choosing W to maximize class separation in the projected space.

![Two elongated parallel clusters with the PCA direction along their length and the LDA direction across them, plus histograms of each projection](figures/pca_vs_lda.png)

**Figure:** Simulated data from two classes. The direction of greatest variance (PC1) runs along both classes, so projecting onto it mixes them. The LDA direction separates them.

## Fisher's Criterion (2-class case)

Let $M_k = \frac{1}{N_k} \sum_{n \in C_k} x_n$ be the class mean in the original space, and $m_k = w_1^T M_k$ be the projected class mean.

We want the projected means to be far apart *relative to* the projected within-class spread.

**Fisher's criterion:**

$$J(w_1) = \frac{(m_2 - m_1)^2}{s_1^2 + s_2^2}$$

where $s_k^2 = \sum_{n \in C_k}(y_n - m_k)^2$ is the within-class scatter (the variance without dividing by $N_k$) in projected space. This is the same criterion as in [Lecture 3.1](https://depasquale-lab.github.io/BE559/lectures/Lecture3.1.html#fisher-s-linear-discriminant). Writing it in matrix form lets us extend it to many dimensions and classes.

## Rewriting in Matrix Form

Define:
- **Between-class covariance:** $S_B = (M_2 - M_1)(M_2 - M_1)^T$ (D×D, "covariance of the means"; this is the unweighted 2-class form — see the multiclass definition below for the $N_k$-weighted version, which differs by a constant when $K=2$ and gives the same maximizing direction)
- **Within-class covariance:** $S_W = \sum_k S_k$ where $S_k = \sum_{n \in C_k}(x_n - M_k)(x_n - M_k)^T$

Then:

$$J(w_1) = \frac{w_1^T S_B w_1}{w_1^T S_W w_1}$$

## Multiclass LDA (K classes)

For K classes and projection to P dimensions:

$$J(W) = \text{Trace}\!\left((W^T S_W W)^{-1}(W^T S_B W)\right)$$

**Variance decomposition:**

$$S_T = S_B + S_W$$

where:
- $S_T = \sum_n (x_n - M)(x_n - M)^T$ — total variance (easy to compute)
- $S_W = \sum_k \sum_{n \in C_k} (x_n - M_k)(x_n - M_k)^T$ — within-class (easy to compute)
- $S_B = S_T - S_W = \sum_k N_k(M_k - M)(M_k - M)^T$ — between-class

![Three clusters with arrows from the grand mean to a point, from the grand mean to its class mean, and from the class mean to the point](figures/scatter_decomposition.png)

**Figure:** For one data point, the vector from the grand mean $M$ to $x_n$ (total) is the vector from $M$ to the class mean $M_k$ (between) plus the vector from $M_k$ to $x_n$ (within). When we sum the outer products over all points, the cross terms cancel, which leaves $S_T = S_B + S_W$.

**Intuition:** $J(W)$ is large when:
- Between-class covariance $S_B$ is large (means are spread out)
- Within-class covariance $S_W$ is small (each class is tight)
