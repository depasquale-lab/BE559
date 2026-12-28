# Module 5: Neural networks

```{note}
Lecture notes and homework are listed in the sidebar and below.
```

Modules 1–4 covered four problem types (regression, classification, clustering, dimensionality reduction), each with a *specific* model class. Module 5 introduces neural networks, a single function class that can do **all** of them, and more. The trade-off is the central theme of the module:

| Linear / probabilistic models (Modules 1–4) | Neural networks |
|---|---|
| Weaker, easier to fit | Stronger, harder to fit |
| More guarantees (convexity, closed-form, identifiability) | Fewer guarantees (non-convex, local minima, harder to interpret) |

## Topics

- Gradient descent, automatic differentiation
- Backpropagation
- Programming neural networks
- Loss functions and information theory

```{tableofcontents}
```

## Summary of key concepts

| Concept | Idea |
|---|---|
| Perceptron | Single linear-classifier neuron; converges if data linearly separable |
| Perceptron learning rule | $w_{t+1} = w_t + \eta\, x_n y_n$ for misclassified points |
| XOR / nonlinear separability | Single perceptron cannot solve XOR; multilayer can |
| MLP | Stacked linear layers + nonlinear activations; universal function approximator |
| Loss functions | MSE ↔ Gaussian LL (regression), cross-entropy ↔ Bernoulli LL (classification) |
| Activation | sigmoid (saturating), ReLU (piecewise linear, mitigates vanishing gradients) |
| Backprop | Reverse-mode autodiff over computational graph; cost ≈ forward pass |
| Local minima | Mitigated by Adam/SGD-with-momentum + multiple restarts |
| Vanishing gradients | Mitigated by ReLU + adaptive optimizers + careful initialization |
| CNN | Convolution (weight sharing) + nonlinearity + pooling (shift invariance) |
| Receptive field | Region of input that influences one deep-layer unit; grows with depth |
| Autoencoder | Encoder–bottleneck–decoder; linear case = PCA; VAE = generative version |
| RNN / LSTM | Recurrent hidden state for sequential data; LSTM's gates address long-range memory |
| Transformer | Attention-based architecture; supplants RNN/LSTM for most modern tasks |
