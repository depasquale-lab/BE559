# Lecture 2.1: Model Fitting and Regression, Part I

**Lecture slides:** [PDF](slides/Lecture2.1.pdf) (Spring 2026)

**Reading:**

- [Bishop](https://www.microsoft.com/en-us/research/wp-content/uploads/2006/01/Bishop-Pattern-Recognition-and-Machine-Learning-2006.pdf): 1.1 (polynomial curve fitting), 3.1 (linear basis function models), 5.2.4 (gradient descent)
- [Hastie, Tibshirani, and Friedman](https://www.sas.upenn.edu/~fdiebold/NoHesitations/BookAdvanced.pdf): 2.3.1 (linear models and least squares), 3.2 (linear regression)

## What is model fitting?

- **Data generating process** $\rightarrow$ **observed data**: some process in the world, plus noise, produces the data we see. Probability describes this direction.
- **Observed data** $\rightarrow$ **data generating process**: we only have the data, and want to work back to the process. This is statistics, and **model fitting** is how we do it.

## Why linear models?

- They are the simplest useful models.
- They come with guarantees about fitting: there is a single best answer and we can find it.
- They are the foundation for what comes later: generalized linear models ([Lecture 2.5](https://depasquale-lab.github.io/BE559/lectures/Lecture2.5.html)) and neural networks ([Module 5](https://depasquale-lab.github.io/BE559/modules/module5.html)).

## Regression V1.0: describe the data

Example: predict a person's foot length ($y$) from their arm length ($x_1$) and height ($x_2$).

For person $i$, with $P$ predictors:

$$y_i \approx \hat{y}_i = \sum_{j=1}^{P} w_j x_{ij}$$

For all $N$ people at once:

$$Y \approx XW = \hat{Y}$$

| Symbol | Size | Meaning |
|---|---|---|
| $Y$ | $N \times 1$ | observed outputs |
| $X$ | $N \times P$ | one row per observation, one column per predictor |
| $W$ | $P \times 1$ | weights (what we fit) |
| $\hat{Y}$ | $N \times 1$ | model predictions |

A good $W$ puts the line close to the points; a bad $W$ puts it far away.

**Including an intercept.** To fit $\hat{y} = w_0 + w_1 x_1 + \dots + w_P x_P$, add a column of ones to $X$. Then $X$ is $N \times (P+1)$ and $W$ is $(P+1) \times 1$, and nothing else changes.

🚩 **Common mistake:** leaving out the column of ones. The fit runs without complaint, but the line is forced through the origin.

### Neural network interpretation

![Network with inputs x1 to xP, each connected by a weight to one output that sums them](figures/regression_network.png)

**Figure:** Linear regression as a network. Each input $x_j$ connects to the output through a weight $w_j$, and the output sums its weighted inputs to give $\hat{y}$.

- Inputs $x_j$ are input neurons, the $w_j$ are synaptic weights, and the output neuron sums its weighted inputs.
- Neural networks are trained with gradient descent, using backpropagation to compute the gradient. A linear model can be fit in exactly the same way.

## Regression V2.0: predict new data

Describing the data we have is not enough. The real goal: **given the data, best predict *new* data.**

### Polynomial regression

What if the relationship between $x$ and $y$ is not a straight line?

- Linear: $\hat{y} = w_0 + w_1 x$
- Quadratic: $\hat{y} = w_0 + w_1 x + w_2 x^2$
- Cubic: $\hat{y} = w_0 + w_1 x + w_2 x^2 + w_3 x^3$

![Three panels showing the same three data points fit with a line, a quadratic, and a cubic](figures/poly_three_points.png)

**Figure:** Three data points fit with polynomials of increasing order. The line misses the points slightly. The quadratic passes through all three. So does the cubic, but so do infinitely many other cubics (two are shown), and they disagree about new data.

Polynomial regression is still *linear* regression, because $\hat{y}$ is linear in the weights. In the network picture the inputs are now $1, x, x^2, \ldots, x^{100}$, going from simple to complex relationships.

### Matrix form for $p = 2$

$$\underbrace{\begin{bmatrix} y_1 \\ y_2 \\ \vdots \\ y_N \end{bmatrix}}_{Y} \approx \underbrace{\begin{bmatrix} 1 & x_1 & x_1^2 \\ 1 & x_2 & x_2^2 \\ \vdots & \vdots & \vdots \\ 1 & x_N & x_N^2 \end{bmatrix}}_{X} \underbrace{\begin{bmatrix} w_0 \\ w_1 \\ w_2 \end{bmatrix}}_{W}$$

In the homework you will do this for a polynomial of arbitrary order.

## Objective function

How good is a particular $W$? Measure the squared error:

$$J(W) = \frac{1}{2}\sum_{i=1}^{N}(y_i - \hat{y}_i)^2$$

The $\frac{1}{2}$ does not move the minimum. It cancels the 2 that appears when we take the derivative.

## Gradient descent

1. Start with a guess for $w$.
2. Compute the gradient $\frac{\partial J}{\partial w}$.
3. Take a step downhill:

$$w_{t+1} = w_t - \alpha\,\frac{\partial J}{\partial w}\bigg|_{w_t}$$

4. Repeat 2 and 3 until $J$ stops changing and/or the gradient is small.

$\alpha$ is the **learning rate**: how big a step we take.

![Two panels showing gradient descent on a parabola with a small and a too-large learning rate](figures/gradient_descent.png)

**Figure:** Gradient descent on a one-dimensional $J(w)$. Left: with a suitable learning rate, each step moves toward the minimum, and steps shrink as the slope flattens. Right: with a learning rate that is too large, each step overshoots and $J$ grows.

🚩 **Common mistake:** if $J$ grows from one step to the next, check the learning rate and the sign of the update before anything else. $w_t + \alpha\,\partial J/\partial w$ goes *uphill*.

$\Rightarrow$ The same method is used for neural networks. For a worked example in code, see the [gradient descent walkthrough](https://depasquale-lab.github.io/BE559/lectures/gradient_descent_walkthrough.html).
