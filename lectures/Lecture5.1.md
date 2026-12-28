# Lecture 5.1: Neurons, the Perceptron, and Autodiff

**Lecture slides:** [PDF](slides/Lecture5.1.pdf) (Spring 2025)

## Why "Neural" Networks?

The neuron metaphor (cell body, dendrites, axon, synapses) maps onto a unit that:

1. **Linearly sums its inputs** — like dendritic integration.
2. **Nonlinearly transforms** that sum into an output — like the spike threshold of a real neuron.
3. **Connects via modifiable synapses** — the weights that get learned.

A linear regression model is one neuron *without* the nonlinearity:

$$\hat{y} = Wx \quad\text{(linear regression)} \quad\longrightarrow\quad \hat{y} = f(Wx) \quad\text{(neural network unit)}$$

The activation function $f$ (e.g., sigmoid, ReLU, sign) is what makes the neuron nonlinear and what makes networks of them powerful.

## The Perceptron (Rosenblatt, 1958)

The perceptron is a single-neuron classifier with the **sign** activation:

$$\hat{y} = f(w^T x), \quad f(z) = \text{sign}(z) = \begin{cases} +1 & w^T x > 0 \\ -1 & w^T x < 0 \end{cases}$$

By convention $y = +1$ for one class and $y = -1$ for the other. The decision boundary $w^T x = 0$ is a hyperplane.

![Left, two inputs summed and passed through a step function; right, two classes separated by a line perpendicular to the weight vector](figures/perceptron.png)

**Figure:** Left: a perceptron sums its weighted inputs, then applies a step. Right: simulated data from two classes. The boundary is perpendicular to $w$, which points toward the $+1$ class. (This boundary does not pass through the origin, so it needs a bias term, or a constant input of 1.)

**Perceptron learning rule.** For each misclassified point $(x_n, y_n)$:

$$w_{t+1} = w_t + \eta\, x_n y_n$$

This is gradient descent on the per-point error $E_n = -w^T x_n y_n$ (only counted when $\text{sign}(w^T x_n) \neq y_n$).

**Guarantees and failures:**

- **Local guarantee:** the error on the *current* misclassified point is always reduced.
- **No global guarantee:** the update may misclassify other points that were previously correct.
- **Convergence theorem (Novikoff):** if the data are *linearly separable*, the perceptron rule will find a separating hyperplane in finite time.

**Why the perceptron failed:**

1. It can only handle **2 classes**.
2. It can only handle **linearly separable** data.

The classic counterexample is **XOR** (exclusive or):

| $x_1$ | $x_2$ | XOR |
|---|---|---|
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

![The four XOR points in the input plane, with the two classes on opposite corners](figures/xor.png)

**Figure:** XOR in the input space. The two classes sit on opposite corners of the square, so no straight line separates them.

No single line in $(x_1, x_2)$ space separates the 1s from the 0s. Minsky and Papert's 1969 book formalized this limit, the result was widely taken as a problem with *all* neural networks, and interest and funding dropped through the 1970s (part of the first "AI winter"). The fix, multilayer networks trained with backpropagation, took until the mid-1980s to take hold.

## PyTorch and Autodiff

PyTorch's three "special" features:

1. **Tensors** — multidimensional arrays, much like NumPy arrays, that can also live on a GPU and keep track of gradients (features 2 and 3). Stitch together examples into batches as an extra leading dimension.
2. **GPU support** — matrix multiplications and convolutions parallelize across thousands of GPU cores. The 2012 AlexNet paper demonstrated this using two GPUs, and modern training depends on it.
3. **Automatic differentiation** — gradients of arbitrary functions, computed exactly and efficiently.

**Why autodiff matters.** For linear regression $E = \|Wx - y\|^2$, the gradient $\partial E/\partial W$ is a one-line analytic expression. For a two-layer network $E = \|W_2 f(W_1 x) - y\|^2$, the gradient with respect to $W_1$ already requires the chain rule, and a typical modern network has dozens of layers with millions of parameters. Computing those gradients by hand is impractical and error-prone.

**Why not just use numerical gradients?** Finite differences ($\partial f/\partial w \approx (f(w + \delta) - f(w))/\delta$) require **$D+1$ function evaluations** for a $D$-dimensional parameter — utterly infeasible for million-parameter networks. They also introduce floating-point cancellation error.

**Reverse-mode autodiff (a.k.a. backpropagation).** Build a *computational graph* of the function: each node is an elementary operation (add, multiply, log, tanh, etc.) whose local derivative is known analytically.

1. **Forward pass:** evaluate the function, saving every intermediate value.
2. **Backward pass:** apply the chain rule node-by-node, multiplying local gradients in reverse order. Saved forward values get reused — no re-evaluation needed.

![Computational graph from x to f through five steps, with values above and local derivatives below](figures/computational_graph.png)

**Figure:** The graph of $f = \tanh\!\left(\ln\left[1 + \frac{2xz}{\sin y}\right]\right)$ at $x = 1$, $y = \pi/2$, $z = 1$. The forward pass (blue) stores the value at each node. The backward pass (orange) multiplies the local derivatives to give $\partial f/\partial x$.

The cost of one full gradient is a small constant multiple of one forward evaluation, regardless of how many parameters there are.

**A historical note.** Reverse-mode autodiff is older than most realize:

- 1964: Wengert — forward-mode autodiff
- 1970: Seppo Linnainmaa — reverse-mode autodiff
- 1974: Werbos — applied to neural networks (i.e., backprop)
- 1985–86: LeCun (1985) and Rumelhart, Hinton, and Williams (1986) "rediscover" backprop and bring it into mainstream ML

The algorithm existed for well over a decade before most of the field took it up.

🚩 **Common mistake:** PyTorch *adds* each new gradient to the one already stored in `.grad`. If you do not call `optimizer.zero_grad()` (or `w.grad.zero_()`) before each backward pass, you step along the sum of all past gradients, and training misbehaves without an error.
