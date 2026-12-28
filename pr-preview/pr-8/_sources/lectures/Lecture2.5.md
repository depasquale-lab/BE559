# Lecture 2.5: Elastic Net, Logistic Regression, and GLMs

**Lecture slides:** [PDF](slides/Lecture2.5.pdf) (Spring 2026)

**Reading:**

- [Bishop](https://www.microsoft.com/en-us/research/wp-content/uploads/2006/01/Bishop-Pattern-Recognition-and-Machine-Learning-2006.pdf): 4.3.2 (logistic regression), 4.3.6 (link functions)
- [Hastie, Tibshirani, and Friedman](https://www.sas.upenn.edu/~fdiebold/NoHesitations/BookAdvanced.pdf): 3.4.3 (elastic net and other penalties), 4.4 (logistic regression)

## Elastic net

Combine the ridge and LASSO penalties:

$$\lambda\sum_{j=1}^{P}\left(\alpha w_j^2 + (1-\alpha)|w_j|\right)$$

- $\alpha = 1$: ridge. $\alpha = 0$: LASSO.
- Selects predictors like LASSO, and shares weight among correlated predictors like ridge.

🚩 **Common mistake:** in scikit-learn's `ElasticNet`, `alpha` is the overall strength ($\lambda$ here), and the mix is `l1_ratio`, where `l1_ratio=1` is LASSO. That is the opposite direction from $\alpha$ above.

### Other penalties

More generally we could penalize $\sum_j |w_j|^q$:

![Contours of constant penalty for q equal to 4, 2, 1, 0.5, and 0.1](figures/lq_balls.png)

**Figure:** Sets of weights $(w_1, w_2)$ with the same penalty $|w_1|^q + |w_2|^q = 1$. $q = 2$ is ridge (a circle) and $q = 1$ is LASSO (a diamond). For $q \leq 1$ the corners lie on the axes, where one weight is exactly 0.

## Summary of penalties and probability models

| Method | Loss | Penalty | Likelihood | Prior |
|---|---|---|---|---|
| Regression | $\lVert y - \hat{y}\rVert^2$ | none | Gaussian | uniform (flat) |
| Ridge | $\lVert y - \hat{y}\rVert^2$ | $\lVert w\rVert^2$ | Gaussian | Gaussian |
| LASSO | $\lVert y - \hat{y}\rVert^2$ | $\sum_j\lvert w_j\rvert$ | Gaussian | Laplace |
| Logistic regression | cross-entropy | any of the above | Bernoulli | any of the above |
| Poisson regression | Poisson $-\log L$ | any of the above | Poisson | any of the above |

The last two rows are **generalized linear models (GLMs)**, the topic for the rest of this lecture. In network terms, we add a nonlinearity (for example a sigmoid) at the output neuron.

## Binary data

Example: a decision-making experiment. A subject sees a tilted stimulus and reports whether it is left (0) or right (1) of vertical (90°). We want to predict the choice $y$ from the angle $x$.

![Simulated binary choices against stimulus angle, with a straight-line fit that goes above 1 and below 0 and a logistic fit that stays between them](figures/binary_data.png)

**Figure:** Simulated choices against stimulus angle. The linear fit predicts values above 1 and below 0. The logistic fit stays between them.

Linear regression is the wrong model here:

- It predicts $\hat{y} > 1$ and $\hat{y} < 0$, which cannot be choices or probabilities.
- The noise is not Gaussian: $y$ is only ever 0 or 1.

Use a **Bernoulli** distribution instead, where $p$ is the probability that $y = 1$:

$$f(y; p) = p^y(1-p)^{1-y}$$

## Generalized linear models

$$\underbrace{XW}_{\text{linear predictor}} \rightarrow \underbrace{f(XW)}_{\text{inverse link function}} \rightarrow \underbrace{y \sim P(y \mid f(XW))}_{\text{observation model}}$$

- **Observation model:** pick the distribution that matches the data (Bernoulli for binary data, Poisson for counts).
- **Inverse link function:** maps the linear predictor onto valid parameter values. Choose it so that the log-likelihood is **concave**.

### Why concave?

A function $g$ is concave if the line between any two points on its graph never lies above the graph:

$$g(ta + (1-t)b) \geq t\,g(a) + (1-t)\,g(b), \qquad 0 \leq t \leq 1$$

- For a concave function, any local maximum is a global maximum. Gradient ascent cannot get stuck in the wrong place.
- If it is *strictly* concave, there is only one maximum.

![Left, a concave curve with a line between two points below it; right, a curve with two peaks where one ascent path stops at the lower peak](figures/concave.png)

**Figure:** Left: a concave function. Right: a function that is not concave. Gradient ascent from the left starting point stops at the lower peak.

## Logistic regression

Use the **logistic** (sigmoid) function as the inverse link:

$$f(x) = \frac{1}{1+\exp(-wx)}$$

![Logistic curves for three values of w, showing larger w gives a steeper rise](figures/logistic.png)

**Figure:** The logistic function for three values of $w$. Output is always between 0 and 1. Larger $w$ makes the transition steeper.

### Log-likelihood

$$\log L = \sum_{i=1}^{N}\Big[y_i\log f(x_iw) + (1-y_i)\log\big(1 - f(x_iw)\big)\Big]$$

The negative of this is called the **cross-entropy** loss.

🚩 **Common mistake:** computing `np.log(f)` when `f` has rounded to exactly 0 or 1. You get `-inf` or `nan`, and it spreads to every later step. Clip `f` slightly away from 0 and 1, for example with `np.clip(f, 1e-12, 1 - 1e-12)`.

### Fitting

There is no analytic solution, so use the gradient. We are *maximizing*, so this is gradient **ascent**, with a plus sign:

$$w_{t+1} = w_t + \alpha\,\frac{\partial \log L}{\partial w}$$

$$\boxed{\frac{\partial \log L}{\partial w} = X^T\big(y - f(Xw)\big)}$$

Compare with linear regression, where $f$ is the identity: $X^T(y - Xw) = X^Ty - X^TXw$. It is the same formula: the prediction error, weighted by the inputs. (In Lecture 2.2 the sign is flipped because there we minimized $J$.)

## Supplement: deriving the gradient

For one data point, let $z = xw$ and $f = f(z) = \frac{1}{1+e^{-z}}$.

The derivative of the logistic function is

$$\frac{\partial f}{\partial z} = \frac{e^{-z}}{(1+e^{-z})^2} = f(1-f)$$

and $\frac{\partial z}{\partial w} = x$, so by the chain rule

$$\frac{\partial f}{\partial w} = f(1-f)\,x$$

Now differentiate the log-likelihood:

$$\frac{\partial \log L}{\partial w} = \left[\frac{y}{f} - \frac{1-y}{1-f}\right]\frac{\partial f}{\partial w} = \left[\frac{y}{f} - \frac{1-y}{1-f}\right]f(1-f)\,x$$

$$= \big[y(1-f) - (1-y)f\big]\,x = (y - f)\,x$$

Summing over data points gives $X^T(y - f(Xw))$.
