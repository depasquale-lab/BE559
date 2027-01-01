# Lecture 2.2: Model Fitting and Regression, Part II

**Lecture slides:** [PDF](slides/Lecture2.2.pdf) (Spring 2026)

**Reading:**

- [Bishop](https://www.microsoft.com/en-us/research/wp-content/uploads/2006/01/Bishop-Pattern-Recognition-and-Machine-Learning-2006.pdf): 1.1 (overfitting and regularization), 3.1.1 (least squares), 3.1.4 (regularized least squares)
- [Hastie, Tibshirani, and Friedman](https://www.sas.upenn.edu/~fdiebold/NoHesitations/BookAdvanced.pdf): 2.9 (model selection), 3.2 (least squares), 3.4.1 (ridge)

## Recap

- Model: $\hat{Y} = XW$
- Objective: $J = \frac{1}{2}\sum_i (y_i - \hat{y}_i)^2$
- Fit with gradient descent: $w_{t+1} = w_t - \alpha\,\frac{\partial J}{\partial w}$

With one weight, $J$ is a bowl (a parabola). With two weights, it is a bowl over the $(w_1, w_2)$ plane, usually drawn as contours. Either way there is one bottom.

![Elliptical contours of the objective over two weights, with gradient descent steps leading to the minimum](figures/gd_contours.png)

**Figure:** Gradient descent on an example $J(w_1, w_2)$. Each ellipse joins weights with equal $J$. Every step is perpendicular to the contour it starts from, and the steps shrink near the minimum.

Today: how to compute $\frac{\partial J}{\partial w}$, and how to choose between models.

## The gradient, one weight at a time

$$J = \frac{1}{2}\sum_{i=1}^{N}\left(y_i - \sum_{j=1}^{P} x_{ij}w_j\right)^2$$

Take the derivative with respect to one weight, $w_k$:

$$\frac{\partial J}{\partial w_k} = \sum_{i=1}^{N}\left(y_i - \sum_{j=1}^{P} x_{ij}w_j\right)\left(-\sum_{j=1}^{P}x_{ij}\frac{\partial w_j}{\partial w_k}\right)$$

$\frac{\partial w_j}{\partial w_k}$ is 1 when $j = k$ and 0 otherwise (this is the Kronecker delta, $\delta_{jk}$), so only one term of the last sum survives:

$$\frac{\partial J}{\partial w_k} = \sum_{i=1}^{N}\left(y_i - \sum_{j=1}^{P} x_{ij}w_j\right)(-x_{ik})$$

## The gradient in matrix form

Stack all $P$ of those derivatives:

$$\frac{\partial J}{\partial W} = -X^T(Y - XW) = -X^TY + X^TXW$$

Check the sizes: $X^T$ is $P \times N$ and $Y - XW$ is $N \times 1$, so the gradient is $P \times 1$: one number per weight, the same shape as $W$.

🚩 **Common mistake:** if your gradient does not have the same shape as $W$, something is transposed. NumPy may broadcast the mismatched shapes instead of raising an error, so print `.shape` for both. The usual culprit is `y` with shape `(N,)` next to `X @ W` with shape `(N, 1)`: their difference is `(N, N)`.

### An easier way

[The Matrix Cookbook](http://matrixcookbook.com) lists derivatives like this one. Identity 78:

$$\frac{\partial}{\partial x}(Bx+b)^TC(Dx+d) = B^TC(Dx+d) + D^TC^T(Bx+b)$$

Write $J = \frac{1}{2}(Y - XW)^T(Y - XW)$ and match terms: $B = D = -X$, $b = d = Y$, $C = \frac{1}{2}I$. This gives $-X^T(Y - XW)$ again.

## Analytic solution

At the minimum the gradient is zero:

$$-X^TY + X^TXW = 0$$

$$X^TX\,W = X^TY $$

These are the **normal equations**. Solve for $W$:

$$\boxed{W^* = (X^TX)^{-1}X^TY}$$

- No iteration and no learning rate.
- Needs $X^TX$ to be invertible. That fails if one predictor is an exact linear combination of others, or if there are more weights than data points.

$\Rightarrow$ For linear regression we could always use this. We learn gradient descent because most models do not have an analytic solution.

## Picking the best model

Which polynomial order should we use?

![Three panels showing a first-, third-, and tenth-order polynomial fit to the same simulated noisy data](figures/under_over_fit.png)

**Figure:** Simulated data from a smooth curve (dashed) plus noise, fit with three polynomial orders. Left: too simple, misses the shape. Middle: about right. Right: too complex, chases the noise.

- **Scenario 1, overfitting:** the model is too complex. It fits these data very well, including the noise, and predicts new data badly.
- **Scenario 2, underfitting:** the model is too simple to capture the relationship.

## Regularization

One solution: keep the complex model, but discourage large weights.

$$J = \frac{1}{2}\lVert Y - XW\rVert^2 + \frac{\lambda}{2}\lVert W\rVert^2$$

- First term: fit the data.
- Second term: keep the weights small.
- $\lambda \geq 0$ sets the balance.

This is **ridge regression**, also called $\ell_2$ regularization. It stops the higher-order terms from dominating unless the data support them.

The gradient gains one term:

$$\frac{\partial J}{\partial W} = -X^TY + X^TXW + \lambda W$$

Set it to zero:

$$\boxed{W^* = (X^TX + \lambda I)^{-1}X^TY}$$

### What does $\lambda$ do?

![Three panels showing a tenth-order polynomial fit with zero, moderate, and strong ridge penalties](figures/ridge_lambda.png)

**Figure:** The same simulated data and tenth-order polynomial, fit with increasing $\lambda$. With $\lambda = 0$ the curve chases the noise. A moderate $\lambda$ gives a smooth curve near the true one. With a very large $\lambda$ the weights approach zero and the curve flattens.

- $\lambda = 0$: ordinary regression.
- $\lambda$ grows: $W^*$ shrinks toward 0.

![Top: loss, ridge penalty, and their sum against one weight, for a small and a large lambda. Bottom: the two slopes, which cross at the minimum of the sum](figures/ridge_penalty.png)

**Figure:** Top row: one weight, with the loss smallest at $w = 3$. The penalty is smallest at $w = 0$, so the minimum of the sum lies in between. A larger $\lambda$ makes the penalty steeper and pulls the minimum closer to 0.

The bottom row shows why the minimum lands there. The slope of the sum is $(w - 3) + \lambda w$. It is zero when the pull toward the data, $3 - w$, equals the pull toward zero, $\lambda w$, which gives $w^* = \frac{3}{1+\lambda}$. So the minimum is where the two slopes cancel, not where the loss and penalty curves cross.

🚩 **Common mistake:** the intercept is usually *not* penalized. If you penalize $w_0$ and the data are not centered, a large $\lambda$ drags every prediction toward 0 instead of toward the mean of $y$. Center $y$ and the predictors first, or leave $w_0$ out of the penalty. Library versions such as `sklearn.linear_model.Ridge` leave it out for you.

$\Rightarrow$ How do we choose $\lambda$? Next lecture.
