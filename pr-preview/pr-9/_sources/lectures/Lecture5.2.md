# Lecture 5.2: MLPs and Universal Function Approximation

**Lecture slides:** [PDF](slides/Lecture5.2.pdf) (Spring 2025)

## Solving XOR with Multiple Perceptrons

XOR is not linearly separable, but it can be expressed as the *combination* of operations that **are** linearly separable:

$$\text{XOR}(x_1, x_2) = \text{AND}(\text{OR}(x_1, x_2), \text{NAND}(x_1, x_2))$$

Each of OR, NAND, and AND is a linear classifier — implementable by a single perceptron.

| Unit | Weights | Bias | Decision |
|---|---|---|---|
| OR ($z_1$) | $w_{11}=1, w_{12}=1$ | $b_1 = -0.5$ | fires when $x_1 + x_2 > 0.5$ |
| NAND ($z_2$) | $w_{21}=-1, w_{22}=-1$ | $b_2 = 1.5$ | fires when $x_1 + x_2 < 1.5$ |
| AND (output) | $\alpha_1 = 1, \alpha_2 = 1$ | $b_3 = -1.5$ | fires when both $z_1$ and $z_2$ are 1 |

![The four XOR points after the hidden layer, plotted by OR and NAND outputs, separated by a straight line](figures/xor_hidden.png)

**Figure:** The same four XOR points after the hidden layer. Inputs (0,1) and (1,0) both land on (1,1), and a single line now separates the classes.

**Conceptual punchline:** the hidden layer (OR + NAND) maps the inputs $(x_1, x_2)$ into a new space $(z_1, z_2)$ where the data **are** linearly separable. The hidden layer learns a *representation* in which a simple linear classifier (the output layer) can succeed.

## Multilayer Perceptrons (MLPs)

An MLP stacks layers:

$$z_1 = f(W_1 x + b_1), \quad z_2 = f(W_2 z_1 + b_2), \quad \ldots, \quad \hat{y} = f(W_L z_{L-1} + b_L)$$

![Network with three inputs, two hidden layers of four units, and one output](figures/mlp.png)

**Figure:** An MLP with two hidden layers. Every unit sums its weighted inputs and applies a nonlinearity. Biases are not drawn.

- Each layer is a linear transform plus a nonlinearity. The output layer's $f$ depends on the task: the identity for regression, a sigmoid for binary classification.
- Without the nonlinearity $f$, the composition $W_L \cdots W_1 x$ collapses to a single linear map. Nonlinearity between layers is what gives depth its power.
- Trained with gradient descent on a loss function:
  - **MSE loss** $\sum_n (\hat{y}_n - y_n)^2$ corresponds to the negative log-likelihood of a Gaussian noise model — natural for regression.
  - **Cross-entropy loss** $-\sum_n \left[y_n \log \hat{y}_n + (1-y_n)\log(1-\hat{y}_n)\right]$ corresponds to the negative log-likelihood of a Bernoulli — natural for binary classification.

**Activation functions:** the canonical choices are the sigmoid $\sigma(x) = 1/(1+e^{-x})$ (smooth, saturates, used historically) and the rectified linear unit ReLU $f(x) = \max(0, x)$ (piecewise linear, fast, widely used in modern networks).

## Universal Function Approximation

> **Theorem (informal):** A neural network with at least one hidden layer of sufficient width can approximate any continuous function on a closed and bounded domain to arbitrary precision.

**Why is this plausible?** Consider a single sigmoid hidden unit $\sigma(wx + b)$. By varying $w$ and $b$, you can build any sigmoid step:

- $w$ controls the steepness (steeper $w$ → sharper transition).
- $b$ shifts the step horizontally, to $x = -b/w$ (which is why bias terms are not optional).

Combine two such units with opposite signs and slightly offset biases, and you get a *bump* — a step up at one location followed by a step down at another. With many such bumps, summed by the output layer, you can build any 1D function as a piecewise-constant approximation.

![Left, two sigmoid steps and their difference, a bump; right, a smooth function approximated by a sum of bumps](figures/sigmoid_bumps.png)

**Figure:** Left: subtracting one sigmoid step from another gives a bump. Right: a sum of 12 bumps approximates a smooth function. More bumps (more hidden units) give a finer approximation.

In higher dimensions a similar idea works, but a single hidden unit is a step along one direction (a ridge, not a localized bump). Localized bumps come from combining several units with different directions. **Width** (more hidden units) increases the resolution of the approximation.

## Why Depth?

Universal approximation only requires *one* hidden layer, in principle. So why ever use deep networks?

- **Re-representation in each layer.** Layer 1 might learn simple features (edges, basic combinations). Layer 2 builds on those (corners, textures). Layer 3 builds on those (object parts). The data, originally hard to classify, become easier to classify after each layer's transformation.
- **Parameter efficiency.** A wide-but-shallow network can express the same function as a deep-but-narrow one, but for some functions it needs exponentially more parameters. Depth can be a more efficient way to compose complex functions.
- **Empirical evidence.** Computer-vision feature visualizations show low-level features (oriented edges, color blobs) in early layers, mid-level features (textures, parts) in the middle, and high-level features (object-like shapes) in the deepest layers — without anyone hand-designing this hierarchy.

**Key takeaway.** A neural network is a function approximator $\hat{y} = F(x)$ whose form is set by the architecture. Universal approximation tells you that a network *can* express the function you need. The actual challenge is choosing an architecture matched to the structure of your data — exactly the focus of CNNs, RNNs, and other specialized architectures.
