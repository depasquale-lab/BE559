# Lecture 2.4: Bayes' Rule, Ridge, and LASSO

**Lecture slides:** [PDF](slides/Lecture2.4.pdf) (Spring 2026)

**Reading:**

- [Bishop](https://www.microsoft.com/en-us/research/wp-content/uploads/2006/01/Bishop-Pattern-Recognition-and-Machine-Learning-2006.pdf): 1.2.3 (Bayesian probabilities), 3.1.4 (ridge and LASSO penalties), 3.3.1 (Gaussian prior on the weights)
- [Hastie, Tibshirani, and Friedman](https://www.sas.upenn.edu/~fdiebold/NoHesitations/BookAdvanced.pdf): 3.2.1 (prostate cancer data), 3.4.1 (ridge), 3.4.2 (LASSO), 3.4.3 (comparison and Bayesian view)

## Recap: maximum likelihood

- Assume $y_i = \hat{y}_i + \varepsilon_i$ with Gaussian noise.
- Maximizing $P(D \mid w)$ gives least squares.

But is $P(D \mid w)$, the probability of the *data given the weights*, what we want? We have the data. We want to know about the weights: $P(w \mid D)$.

## Bayes' rule

**Product rule:**

$$P(X, Y) = P(Y \mid X)P(X)$$

Example: two fair coin flips. $P(\text{two heads}) = P(\text{2nd H} \mid \text{1st H})\,P(\text{1st H}) = \frac{1}{2}\cdot\frac{1}{2} = \frac{1}{4}$.

The product rule works in either order, so $P(Y \mid X)P(X) = P(X \mid Y)P(Y)$. Rearranging gives **Bayes' rule**:

$$P(Y \mid X) = \frac{P(X \mid Y)P(Y)}{P(X)}$$

For models:

$$\underbrace{P(w \mid D)}_{\text{posterior}} = \frac{\overbrace{P(D \mid w)}^{\text{likelihood}}\;\overbrace{P(w)}^{\text{prior}}}{\underbrace{P(D)}_{\text{normalizer}}}$$

- **Likelihood:** how probable are the data, given these weights?
- **Prior:** what did we believe about the weights before seeing the data?
- **Posterior:** what do we believe after seeing the data?
- **Normalizer:** does not depend on $w$, so it does not matter for fitting.

## Ridge is a Gaussian prior

Take a Gaussian likelihood, and a prior that says weights are probably small:

$$P(w_j) = \mathcal{N}(0, \alpha^2)$$

(This $\alpha$ is the prior's standard deviation, not the learning rate.)

$$\log P(w \mid D) = -\frac{1}{2\sigma^2}\lVert y - \hat{y}\rVert^2 - \frac{1}{2\alpha^2}\lVert w\rVert^2 + \text{const}$$

Multiply by $-\sigma^2$, which turns maximizing into minimizing:

$$J = \frac{1}{2}\lVert y - \hat{y}\rVert^2 + \frac{\lambda}{2}\lVert w\rVert^2, \qquad \lambda = \frac{\sigma^2}{\alpha^2}$$

$\Rightarrow$ This is ridge regression. The weights that maximize the posterior are called the **MAP** (maximum a posteriori) estimate.

- Small $\alpha^2$: we are confident the weights are near 0 $\Rightarrow$ large $\lambda$, strong regularization.
- Large $\alpha^2$: we have little prior opinion $\Rightarrow$ small $\lambda$, weak regularization.

## Multilinear regression

Many predictors, one output. The solutions are the ones we already have:

$$w_{\text{OLS}} = (X^TX)^{-1}X^TY \qquad\qquad w_{\text{ridge}} = (X^TX + \lambda I)^{-1}X^TY$$

### Example: prostate cancer data (1989)

Predict log prostate-specific antigen (`lpsa`) from 8 clinical measurements:

| Predictor | Meaning |
|---|---|
| `lcavol` | log cancer volume |
| `lweight` | log prostate weight |
| `age` | age |
| `lbph` | log amount of benign prostatic hyperplasia |
| `svi` | seminal vesicle invasion (0 or 1) |
| `lcp` | log capsular penetration |
| `gleason` | Gleason score |
| `pgg45` | percent of Gleason scores 4 or 5 |

8 predictors plus an intercept gives 9 parameters. Do we need all of them?

### Collinear predictors

Look at the **correlation matrix**, whose entries are

$$\rho_{ab} = \frac{\text{Cov}(a, b)}{\text{SD}(a)\,\text{SD}(b)}$$

- `lpsa` and `lcavol` are correlated. Good: `lcavol` is a useful predictor.
- `lcavol` and `lcp` are correlated with *each other*. This is a problem: the predictors are **collinear**.

Why is it a problem?

- If two predictors carry the same information, the data cannot say how to split the weight between them. A large positive weight on one and a large negative weight on the other fits about as well as sharing it evenly.
- The weights become very sensitive to noise $\Rightarrow$ overfitting and poor generalization.
- The model is more complex than it needs to be.

🚩 **Common mistake:** reading the size of a weight as the importance of a predictor. That only makes sense if the predictors were z-scored first (otherwise the units set the size), and even then collinear predictors can split or trade weight between them.

## LASSO

**L**east **A**bsolute **S**hrinkage and **S**election **O**perator. Change the penalty from squares to absolute values:

$$J = \frac{1}{2}\lVert y - \hat{y}\rVert^2 + \lambda\sum_{j=1}^{P}|w_j|$$

- Shrinks small weights more aggressively than ridge $\Rightarrow$ simpler models.
- Sets some weights to **exactly** zero, so it also selects predictors.

![Loss, penalty, and their sum against one weight; the ridge minimum is near zero and the LASSO minimum is exactly zero](figures/lasso_penalty.png)

**Figure:** One weight, with the loss smallest at $w = 1$ and $\lambda = 1.5$ in both panels. The ridge penalty is flat near 0, so it moves the minimum close to 0 but not onto it. The LASSO penalty has a corner at 0, and here the minimum sits exactly at the corner.

### Bayesian view

LASSO is a **Laplace** (double-exponential) prior on the weights.

![Gaussian and Laplace probability densities with the same variance; the Laplace has a sharp peak at zero](figures/priors.png)

**Figure:** Gaussian (ridge) and Laplace (LASSO) priors with the same variance. The Laplace prior has a sharp peak at 0, which favors weights of exactly zero, and heavier tails, which tolerate a few large ones.

### Ridge vs. LASSO

![Weights plotted against lambda for ridge and LASSO; ridge weights shrink smoothly and LASSO weights reach zero one at a time](figures/ridge_lasso_paths.png)

**Figure:** Weights as $\lambda$ increases, for simulated data with six predictors of which three matter (blue). Ridge weights all shrink smoothly and never reach exactly 0. LASSO weights reach 0 one after another, the unimportant ones (gray) first.

### Downsides of LASSO

- $|w|$ has no derivative at 0, so there is no closed-form solution in general.
- It needs a specialized algorithm: **coordinate descent** or **least angle regression**.
- In Python: `sklearn.linear_model.Lasso`.

🚩 **Common mistake:** scikit-learn calls the penalty strength `alpha`, not `lambda`. Its `Lasso` also divides the squared error by the number of samples, and its `Ridge` does not, so the same `alpha` means very different amounts of regularization in the two.
