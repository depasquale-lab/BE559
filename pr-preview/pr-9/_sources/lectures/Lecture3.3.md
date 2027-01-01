# Lecture 3.3: Naive Bayes Example, k-NN, and Decision Trees

**Lecture slides:** [PDF](slides/Lecture3.3.pdf) (Spring 2024)

## Last time

Probabilistic classifiers give us $P(C_k\mid x)$. We saw 2 methods:

**1. Logistic function of Fisher's linear discriminant**

$$P(C_1\mid x) = \frac{1}{1+\exp(-a)}, \qquad a = W^Tx + W_0, \qquad W = \Sigma^{-1}(\mu_1 - \mu_2)$$

$$W_0 = \ln\left(\frac{P(C_1)}{P(C_2)}\right) - \frac{1}{2}\mu_1^T\Sigma^{-1}\mu_1 + \frac{1}{2}\mu_2^T\Sigma^{-1}\mu_2$$

$\Rightarrow$ Assumes that within-class covariances are equal **and** $P(x\mid C_k) = \mathcal{N}(\mu_k, \Sigma)$.

**2. Naive Bayes**

$$P(C_k\mid x) \propto P(C_k)\prod_{i=1}^{n}P(x_i\mid C_k)$$

$\Rightarrow$ Assumes the features $x_i$ are independent within each class (so no covariance between features).

## Naive Bayes: example

Classify sex from height, weight, and shoe size.

| Sex (class) | $x_1$: height (in) | $x_2$: weight (lb) | $x_3$: shoe size |
|---|---|---|---|
| M | 72 | 180 | 12 |
| M | 71 | 190 | 11 |
| M | 67 | 170 | 12 |
| M | 71 | 165 | 10 |
| F | 60 | 100 | 6 |
| F | 66 | 150 | 8 |
| F | 65 | 130 | 7 |
| F | 69 | 150 | 9 |

We need a model for $P(x_i\mid C_k)$. Let's assume a normal distribution. (Other parametric or nonparametric models would also work.)

$$P(x_i\mid C_k) = \frac{1}{\sqrt{2\pi\sigma_{i,k}^2}}\exp\left(-\frac{(x_i-\mu_{i,k})^2}{2\sigma_{i,k}^2}\right)$$

**Step 1: estimate a mean and standard deviation for each feature in each class.**

| | Height | Weight | Shoe |
|---|---|---|---|
| $\mu_M$ | 70.3 | 176.3 | 11.3 |
| $\sigma_M$ | 2.2 | 11.1 | 1.0 |
| $\mu_F$ | 65.0 | 132.5 | 7.5 |
| $\sigma_F$ | 3.7 | 23.6 | 1.3 |

**Step 2: classify a new person** with height 72, weight 130, shoe size 8. The prior is $\frac{1}{2}$ for each class.

For example, the first term for M is

$$P(x_1 = 72\mid M) = \frac{1}{\sqrt{2\pi}(2.2)}\exp\left(-\frac{(72-70.3)^2}{2(2.2)^2}\right) = 0.13$$

Multiply all the terms:

$$P(M\mid \text{test}) \propto \left(\tfrac{1}{2}\right)(0.13)(6\times10^{-6})(1.3\times10^{-3}) = 5.2\times10^{-10}$$

$$P(F\mid \text{test}) \propto \left(\tfrac{1}{2}\right)(1.9\times10^{-2})(1.7\times10^{-2})(0.29) = 4.5\times10^{-5}$$

(The products use unrounded values.)

**Step 3: compare.** Both are missing the same constant, $\frac{1}{P(x)}$, so it cancels in the ratio:

$$\frac{P(M\mid \text{test})}{P(F\mid \text{test})} = \frac{5.2\times10^{-10}}{4.5\times10^{-5}} \approx 1\times10^{-5}$$

$\Rightarrow$ Classify as F.

🚩 **Common mistake:** reading $4.5\times10^{-5}$ as "the probability of F". These numbers are not probabilities until you divide by their sum. Here that gives $P(F\mid \text{test}) \approx 0.99999$.

### Log odds

$$\text{Log odds} = \ln\left(\frac{P(M\mid \text{test})}{P(F\mid \text{test})}\right) \approx -11$$

Why $\ln$? It makes the two classes symmetric. Flip the ratio and only the sign changes:

$$\ln\left(\frac{P(F\mid \text{test})}{P(M\mid \text{test})}\right) \approx 11$$

- Log odds of 0: the classes are equally likely.
- With many features, add log probabilities instead of multiplying probabilities. A long product of small numbers rounds to 0 on a computer.

## Other common discriminant functions

### 1. k-nearest neighbors (k-NN)

To classify a new point, find the $k$ closest training points and take a majority vote.

> **Figure:** Scatter plot with axes $x_1$ and $x_2$. Class 1 (red) is in the upper left and class 2 (blue) is to the lower right. A new data point (purple) sits near the edge of class 1. A small green circle around it contains one red point ($k=1$, class = 1). A larger orange circle contains two red points and one blue point ($k=3$, class = 1).

**Issues:**

1. How to pick $k$? Larger $k$ $\Rightarrow$ smoother boundaries.
2. How to calculate distance? Euclidean distance is common, but it weights all features equally, even unimportant ones.

![Decision boundaries for a linear classifier and for k-nearest neighbors with k equal to 1, 5, and 25 on the same simulated data](figures/knn_boundaries.png)

**Figure:** The same simulated two-class data classified with a linear boundary and with k-NN. With $k = 1$ the boundary wraps around individual points. It becomes smoother as $k$ grows.

- Boundary becomes smoother as $k$ grows. Choose $k$ by [cross-validation](https://depasquale-lab.github.io/BE559/lectures/Lecture2.3.html#cross-validation).
- Easy to incorporate new training data: there is nothing to refit.
- Becomes less efficient for very large datasets, since every prediction searches the training data. Approximations scale better.

🚩 **Common mistake:** running k-NN on features with different units. In the table above, weight varies by tens and shoe size by ones, so weight would decide almost everything. Z-score the features first, using the training set's mean and standard deviation.

### 2. Decision trees (and forests)

Ask a sequence of questions, each one splitting the data.

> **Figure:** A decision tree for animals. Root: short or tall? Short, then cannot squeak: squirrel; squeaks: rat. Tall, then long neck: giraffe; short neck, then long nose: elephant; short nose, then on land: rhino; in water: hippo.

Important considerations:

- Number of levels in the tree
- Choice of node-splitting functions

$\Rightarrow$ A single tree is often somewhat inaccurate and unstable: a small change in the training data can give a very different tree.

### Random forests

**Idea:** randomly sample the training data (with replacement) and construct *many* trees.

- An example of **bootstrapping** (see [Module 1](https://depasquale-lab.github.io/BE559/modules/module1.html)).
- Specifically, an example of **b**ootstrap **agg**regat**ing**: "**bagging**".
- Each tree also considers only a random subset of the features when it splits, so the trees differ from one another.
- To classify a new point, run it through every tree and take a majority vote.

> **Figure:** A new data point is passed to three trees, each built from a different subset of features. The trees predict class A, class B, and class A. The majority vote is class A.

## Linear algebra review (for Homework 3.1)

How do we project a point onto the discriminant vector?

> **Figure:** Two classes of points in 2-D with the discriminant vector drawn as a solid line, $y_{\text{LDA}}$, through the centroid midpoint $(x_m, y_m)$, and the class boundary drawn as a dashed line perpendicular to it. A data point $(x_1, y_1)$ is joined to the discriminant line by a perpendicular line, $y_p$. They meet at the projected point $(x_1^p, y_1^p)$.

Let the discriminant vector be $W = (a, b)$.

**The discriminant line** has slope $\frac{b}{a}$ and passes through $(x_m, y_m)$:

$$y_{\text{LDA}} = \frac{b}{a}x + y_m - \frac{b}{a}x_m$$

**The perpendicular line** has slope $-\frac{a}{b}$ and passes through the data point $(x_1, y_1)$:

$$y_p = -\frac{a}{b}x + y_1 + \frac{a}{b}x_1$$

**The projected point** is where they meet, $y_{\text{LDA}} = y_p$:

$$-\frac{a}{b}x_1^p + y_1 + \frac{a}{b}x_1 = \frac{b}{a}x_1^p + y_m - \frac{b}{a}x_m$$

Solve for $x_1^p$!
