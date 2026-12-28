# Module 5 Review Questions

Use these to check your understanding of Lectures 5.1–5.3. Where a picture is the natural way to answer, the question says "sketch".

## Q1. Why a Perceptron Has a Nonlinearity

A perceptron computes $\hat{y} = f(w^T x)$ where $f$ is the sign function. The output is meant to be one of two class labels ($\pm 1$).

(a) Without the sign function — i.e., if $\hat{y} = w^T x$ directly — what kind of model is this, and why is it a poor fit for binary classification?

(b) What does the sign function do to the linear score $w^T x$ that makes the perceptron suitable for classification?

## Q2. Perceptron Convergence

The perceptron learning rule updates weights only on misclassified points: $w_{t+1} = w_t + \eta\, x_n y_n$.

(a) This update is gradient descent on the per-point margin error. What does it guarantee on the *current* misclassified point, and why doesn't that extend to the overall training error?

(b) State the perceptron convergence theorem (Novikoff): under what condition does the rule provably terminate with a separating hyperplane?

(c) Minsky and Papert's 1969 critique is often blamed for the AI winter. What did they actually show about single perceptrons, and why was this widely misread as a verdict on neural networks in general?

## Q3. The XOR Problem

XOR is the canonical non-linearly-separable problem: the inputs $(0,1)$ and $(1,0)$ have label 1, while $(0,0)$ and $(1,1)$ have label 0.

(a) **Sketch** the four points on the unit square, labeling each with its class. Use the sketch to explain why no single straight line can separate the 1s from the 0s.

(b) XOR can be expressed as AND(OR, NAND), each of which *is* a single perceptron. Why does this construction make XOR solvable by a hidden layer, even though no single perceptron can solve it?

## Q4. Why Hidden Layers Need a Nonlinearity

An MLP stacks layers as $z_1 = f(W_1 x + b_1),\ z_2 = f(W_2 z_1 + b_2),\ \ldots,\ \hat{y} = f(W_L z_{L-1} + b_L)$.

(a) Suppose $f$ is the identity (no nonlinearity). Show that the entire $L$-layer network collapses to a single equivalent linear-affine map $\hat{y} = W_{\text{eff}}\, x + b_{\text{eff}}$, and give expressions for $W_{\text{eff}}$ and $b_{\text{eff}}$ in terms of the original $W_\ell$ and $b_\ell$.

(b) What does (a) tell you about why every nontrivial neural network puts a nonlinearity between every pair of linear layers?

## Q5. Universal Function Approximation

The universal-approximation theorem states that a neural network with one wide-enough hidden layer can approximate any continuous function on a closed and bounded domain to arbitrary precision.

The lecture's constructive argument shows how *two* sigmoid units with chosen weights and biases can produce a localized "bump" — a step up followed by a step down. Describe the construction, and **sketch** the two individual sigmoids and the resulting bump.

## Q6. Reverse-Mode Autodiff

For a deep network $\hat{y} = F(x; \theta)$, training with gradient descent requires the gradient $\partial E/\partial \theta$ at every step. Reverse-mode autodiff (backprop) computes this gradient as a two-pass algorithm.

What does each pass compute, and why are intermediate values from the forward pass saved?

## Q7. Optimization Challenges

Linear regression has a convex loss surface; neural-network losses generally do not.

**Sketch** a 1D non-convex loss curve $E(w)$ with at least one local minimum and a deeper global minimum. Use the sketch to define a local minimum and explain why it matters for gradient descent.

## Q8. CNNs

A CNN replaces the fully-connected layer of an MLP with a *convolution*: a small filter slid across the input, applying the same weights at every spatial position.

(a) What property of natural images motivates this design, and how does a convolution exploit that property?

(b) The *receptive field* of a unit is the region of the input that influences its output. **Sketch** two stacked convolutional layers (using small filters, e.g. 3×3) showing how a single unit in layer 2 traces back to a larger patch of the input than a unit in layer 1. Use the sketch to explain why the receptive field grows with depth.

(c) Weight sharing in a CNN — using the same filter at every spatial position — is described in the lecture as a form of *implicit regularization*. Explain how it has this effect: what is it about applying the same filter everywhere that makes a CNN harder to overfit than a fully-connected MLP on the same input?

## Q9. Autoencoders

An autoencoder maps $x \to z \to \hat{x}$ via an encoder and decoder, and is trained to minimize $\|x - \hat{x}\|^2$.

(a) Without a constraint, the network could just learn the identity function and reconstruct perfectly. What forces it to learn a useful representation instead?

(b) Replace all activations with the identity (i.e., a linear autoencoder) and train on reconstruction error. What classical Module-4 method does the optimal solution recover?
