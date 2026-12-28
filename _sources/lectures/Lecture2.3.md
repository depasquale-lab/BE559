# Lecture 2.3: Model Selection, Regularization, and Maximum Likelihood

**Lecture slides:** [PDF](slides/Lecture2.3.pdf) (Spring 2026)

**Reading:**

- [Bishop](https://www.microsoft.com/en-us/research/wp-content/uploads/2006/01/Bishop-Pattern-Recognition-and-Machine-Learning-2006.pdf): 1.2.5 (curve fitting with maximum likelihood), 1.3 (model selection), 3.1.1 (maximum likelihood and least squares)
- [Hastie, Tibshirani, and Friedman](https://www.sas.upenn.edu/~fdiebold/NoHesitations/BookAdvanced.pdf): 7.2 (bias, variance, and model complexity), 7.10 (cross-validation), 8.2.2 (maximum likelihood)

## Recap: model selection

Suppose the true relationship is a polynomial of order 1, 2, or 3, and we fit models of order $p = 1, 2, 3$ to each.

- **Loss on the data used for fitting** always goes down (or stays the same) as $p$ increases, whatever the truth is.
- **Loss on new data** is lowest near the true order. It is high when the model is too simple, and rises again when the model is too complex.

$\Rightarrow$ Loss on the training data cannot tell us which model to pick.

## Recap: regularization

$$J = \frac{1}{2}\lVert y - \hat{y}\rVert^2 + \frac{\lambda}{2}\lVert w\rVert^2$$

$\lambda$ is a **hyperparameter**: it is not fit along with $w$, so we need another way to choose it.

## Cross-validation

1. Split the data at random: 80% **train**, 20% **test**.
2. For each value of $\lambda$, fit $w$ using the training data only.
3. Compute the loss on the test data (without the penalty term).
4. Pick $\lambda^*$, the value with the lowest test loss.

![Training and test error plotted against lambda on a log axis; training error rises steadily and test error is U-shaped](figures/cross_validation.png)

**Figure:** Training and test error against $\lambda$ for a tenth-order polynomial fit to simulated data. Training error only rises with $\lambda$. Test error is U-shaped, and $\lambda^*$ is at its minimum.

| | Small $\lambda$ | Large $\lambda$ |
|---|---|---|
| Regularization | weak | strong |
| Model | complex | simple |
| Risk | overfitting | underfitting |

$\lambda^*$ is the hyperparameter that **generalizes** best.

- To make better use of the data, repeat with a different 20% held out each time and average the test losses ($K$-fold cross-validation, here $K = 5$).

🚩 **Common mistake:** anything estimated from the data, including the mean and standard deviation used to z-score the predictors, has to come from the training set only. If you z-score before splitting, information about the test set leaks into the fit and the test loss looks better than it should.

🚩 **Common mistake:** the test loss at $\lambda^*$ is not a fair estimate of performance on new data, because you used the test set to choose $\lambda^*$. To report a final number, hold out a third set that was not used for fitting or for choosing.

## Maximum likelihood

A more general way to think about fitting. Assume each observation comes from a probability distribution with parameters $\theta$:

$$y_i \sim f(y_i \mid \theta)$$

The **likelihood** is the same function, read the other way: the data are fixed and $\theta$ varies.

$$L_i(\theta; y_i) = f(y_i \mid \theta)$$

If the observations are independent and identically distributed (iid), the likelihood of all the data is a product:

$$L(\theta) = \prod_{i=1}^{N} L_i(\theta; y_i)$$

**Maximum likelihood:** choose the $\theta$ that makes the observed data most probable.

In practice we maximize $\log L$. The log turns the product into a sum and does not move the maximum.

🚩 **Common mistake:** computing the product directly. With more than a few hundred points, a product of small numbers underflows to exactly 0 in floating point. Sum the logs instead.

### Maximum likelihood for regression

Assume the data are the model's prediction plus Gaussian noise:

$$y_i = \hat{y}_i + \varepsilon_i, \qquad \varepsilon_i \sim \mathcal{N}(0, \sigma^2)$$

![Scattered points around a regression line, with a Gaussian curve drawn vertically at three positions along the line](figures/gaussian_noise.png)

**Figure:** Simulated data. At every $x$, the model says $y$ has a Gaussian distribution centered on the line, with the same variance $\sigma^2$ everywhere.

so

$$L_i = \frac{1}{\sqrt{2\pi\sigma^2}}\exp\left(-\frac{(y_i - \hat{y}_i)^2}{2\sigma^2}\right)$$

Take the log and sum over observations:

$$\log L = \underbrace{-\frac{N}{2}\log(2\pi\sigma^2)}_{\text{does not depend on } w} - \frac{1}{2\sigma^2}\sum_{i=1}^{N}(y_i - \hat{y}_i)^2$$

$\Rightarrow$ **Maximizing the log-likelihood is the same as minimizing the squared error.** Least squares is what you get by assuming Gaussian noise.

## Summary

- **Cross-validation:** a general procedure for choosing between models, or between hyperparameter values.
- **Regularization:** a systematic way to control model complexity with one parameter.
- **Maximum likelihood:** a general principle for fitting. With Gaussian noise it gives least squares.

Next: where does the regularization term come from? Bayes' rule.
