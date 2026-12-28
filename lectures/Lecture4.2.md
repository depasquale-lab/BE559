# Lecture 4.2: PCA: The Math

**Lecture slides:** [PDF](slides/Lecture4.2.pdf) (Spring 2026)

**Reading:**

- [Bishop](https://www.microsoft.com/en-us/research/wp-content/uploads/2006/01/Bishop-Pattern-Recognition-and-Machine-Learning-2006.pdf): 12.1.1 (maximum variance), 12.1.2 (minimum error)
- [Hastie, Tibshirani, and Friedman](https://www.sas.upenn.edu/~fdiebold/NoHesitations/BookAdvanced.pdf): 14.5.1 (principal components)

## Setting Up the Optimization

We want to find a unit vector $u_1$ (the first principal component direction) such that projecting the data onto $u_1$ gives maximum variance.

The projection of data point $x_n$ onto $u_1$ is the scalar $u_1^T x_n$.

The variance of the projected data is:

$$J = \frac{1}{N} \sum_{n=1}^{N} \left(u_1^T x_n - u_1^T \bar{x}\right)^2$$

where $\bar{x} = \frac{1}{N}\sum_n x_n$ is the sample mean. Expanding:

$$J = \frac{1}{N} \sum_n \left(u_1^T x_n - u_1^T \bar{x}\right)\left(x_n^T u_1 - \bar{x}^T u_1\right) = u_1^T S u_1$$

where $S$ is the **sample covariance matrix**:

$$S = \frac{1}{N} \sum_{n=1}^{N} (x_n - \bar{x})(x_n - \bar{x})^T \quad \text{(D×D matrix)}$$

## Solving via Lagrange Multipliers

Maximize $J = u_1^T S u_1$ subject to $\|u_1\|^2 = 1$ (unit length).

Form the Lagrangian:

$$\mathcal{L} = u_1^T S u_1 + \lambda_1(1 - u_1^T u_1)$$

Setting $\partial \mathcal{L}/\partial u_1 = 0$:

$$2Su_1 - 2\lambda_1 u_1 = 0 \implies \boxed{Su_1 = \lambda_1 u_1}$$

**Result:** $u_1$ is the **eigenvector of $S$** corresponding to the **largest eigenvalue $\lambda_1$**.  
The maximum variance achieved is $J = u_1^T S u_1 = \lambda_1$.

## Finding Additional Principal Components

To find $u_2$, maximize $u_2^T S u_2$ subject to $\|u_2\|=1$ **and** $u_2 \perp u_1$. This yields $Su_2 = \lambda_2 u_2$, i.e., $u_2$ is the eigenvector of $S$ with the second largest eigenvalue.

Continuing, we collect all eigenvectors:

$$U = [u_1 \; u_2 \; \cdots \; u_D] \quad \implies \quad U^T S U = \Lambda$$

where $\Lambda$ is the diagonal matrix of eigenvalues $\lambda_1 \geq \lambda_2 \geq \cdots \geq \lambda_D$.

## Change of Basis / Projection

The data in PC coordinates is:

$$\boxed{Y = U^T X}$$

Here $X$ is $D \times N$ (one sample per column) and has been centered, meaning $\bar{x}$ has been subtracted from every column.

🚩 **Common mistake:** skipping the centering step. $U^TX$ still runs, but the scores are shifted, and an SVD of uncentered data gives a first component that points toward the mean instead of along the direction of greatest variance.

Because eigenvectors of a symmetric matrix are orthonormal ($U^{-1} = U^T$), this is a special, computationally convenient change of basis.

![The same data and one highlighted point in the original axes and in principal component axes](figures/change_of_basis.png)

**Figure:** Simulated data in the original coordinates (left) and in PC coordinates (right). The highlighted point is the same in both panels. Only the axes used to describe it have changed.

To reduce to $P < D$ dimensions, keep only the first $P$ columns of $U$:

$$\tilde{x}_n = U_P^T (x_n - \bar{x}) \quad \text{where } U_P \text{ is } D \times P$$

## PCA as Minimum Reconstruction Error

The variance-maximization derivation above has a dual interpretation: PCA also finds the rank-$P$ subspace that **minimizes reconstruction error**.

Project the (centered) data onto the top-$P$ eigenvectors and back:

$$\hat{X} = U_P U_P^T X$$

$U_P U_P^T$ is the orthogonal projection matrix onto the PC subspace. The reconstruction error is what falls outside that subspace:

$$\|X - U_P U_P^T X\|_F^2$$

PCA minimizes this over all rank-$P$ projections. The two problems — maximize projected variance, minimize reconstruction error — have the same solution.

**SVD unifies both views.** With our convention that $X$ is $D \times N$ (samples in columns), the sample covariance is $S = XX^T/N$, and the **left** singular vectors $u_j$ of the centered $X$ are identical to the eigenvectors of $S$, with eigenvalues $\lambda_j = d_j^2/N$. (If one instead stacks samples in rows, $X$ becomes $N \times D$, $S = X^TX/N$, and the **right** singular vectors play this role — the math is the same, only the orientation flips.) In practice, the SVD of $X$ is preferred numerically (more stable than forming $XX^T$ explicitly).

## Scree Plot — Choosing P

Plot the eigenvalues $\lambda_i$ sorted in decreasing order (variance captured per PC vs. index). 

![Bar chart of eigenvalues in decreasing order with an elbow after the third component](figures/scree.png)

**Figure:** Scree plot for simulated 10-dimensional data built from 3 latent dimensions plus noise. The elbow comes after PC3, and the remaining eigenvalues are small and nearly equal.

- A sharp "elbow" indicates where signal ends and noise begins.
- PCs past the elbow have roughly equal, small eigenvalues — these capture noise.
- Choose $P$ at the elbow.

**Quantitative criterion — proportion of variance explained:**

$$\text{PVE}(P) = \frac{\sum_{j=1}^{P} \lambda_j}{\sum_{j=1}^{D} \lambda_j}$$

A common rule of thumb is to retain enough PCs to explain 90–95% of total variance. PVE is complementary to the scree plot: the elbow identifies a qualitative break, while PVE gives a concrete number to report.

## PCA vs. LDA

PCA finds directions of maximum overall variance, ignoring any class labels. If the direction that separates two classes happens to have low variance, PCA can discard it: the result may still be useful for visualization but not for classification. LDA ([Lecture 4.3](https://depasquale-lab.github.io/BE559/lectures/Lecture4.3.html)) is supervised and explicitly uses class labels to find discriminative directions.
