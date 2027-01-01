# Lecture 5.3: Training Challenges and Specialized Architectures

**Lecture slides:** [PDF](slides/Lecture5.3.pdf) (Spring 2025)

## Two Optimization Challenges

The objective surface $E(w)$ for a neural network is **non-convex** — unlike linear regression, where $E(w)$ is a paraboloid with a unique global minimum.

![Three error curves with gradient descent paths: a single bowl, several valleys, and a long flat plateau](figures/loss_surfaces.png)

**Figure:** Gradient descent on three example curves; orange marks where it stops after a fixed number of steps. Left: a convex function. Middle: two starting points end in different minima, one worse than the other. Right: progress nearly stops where the gradient is close to 0.

**1. Local minima.** Gradient descent can converge to a non-global minimum. *Solutions:* multiple random initializations; momentum; modern optimizers (Adam, Adagrad, RMSprop) that adapt the learning rate per-parameter and use running averages of past gradients to escape shallow basins.

**2. Vanishing gradients.** In deep networks, the gradient signal at early layers is the product of many small Jacobian terms — sigmoid activations have derivatives bounded by $1/4$, so a chain of $L$ sigmoids contributes a factor of at most $(1/4)^L$. Unless the weights are large enough to compensate, the gradient shrinks with depth and the early layers barely learn. *Solutions:*
   - **ReLU activation:** derivative is exactly 0 or 1, so no inherent shrinkage along the active path.
   - **Adaptive optimizers:** scale the effective step size by the recent gradient magnitude, so small gradients still produce meaningful updates.
   - Architecture choices (skip connections, batch normalization) introduced in later courses also help.

![Sigmoid and ReLU functions and their derivatives; the sigmoid derivative peaks at one quarter](figures/activation_derivatives.png)

**Figure:** Sigmoid and ReLU (left) and their derivatives (right). The sigmoid derivative is never more than 1/4 and is near 0 for large inputs of either sign. The ReLU derivative is 1 for any positive input.

The 2012 ImageNet result (AlexNet, Krizhevsky/Sutskever/Hinton) is widely cited as the moment deep learning "took off" — citation rates on deep learning papers jumped sharply after that paper. The combination of ReLU, GPU training, and large labeled datasets was what unblocked depth in practice.

## Convolutional Neural Networks (CNNs)

**Insight.** Image data has *spatial correlation*: nearby pixels are more related than distant pixels, and the same pattern (an edge, a curve) can appear at any location. Hard-coding these inductive biases into the architecture is more parameter-efficient than letting an MLP rediscover them.

**Three building blocks:**

**1. Convolution.** Slide a small filter $W$ across the image, computing a weighted sum at each position. The filter encodes a feature detector; convolution produces a *feature map* showing where in the image that feature appears.

- The **filter size** determines the **receptive field** — the patch of the input that influences a single unit in the next layer.
- A unit's output is high when the local image patch matches the filter pattern. The filter is learned by gradient descent, so the network discovers which features matter.
- Stacking convolutional layers compounds receptive fields: a unit in layer 2 sees a wider region of the input than a unit in layer 1, because each of its inputs already integrates a 3×3 (say) patch from layer 1.

![A five by five image with a vertical edge, a three by three filter, and the three by three feature map](figures/convolution.png)

**Figure:** A filter that detects vertical edges, applied to an image that is dark on the left and bright on the right. The feature map is large where the patch contains the edge and 0 where the patch is uniform.

**2. Nonlinearity.** Typically ReLU. Without it, stacked convolutions collapse to a single linear filter, and depth is wasted (same argument as for MLPs).

**3. Pooling.** Replace each small region of the feature map with its maximum (max-pooling) or average (average-pooling). Effects:

- Provides **shift invariance** — a feature detected at position $i$ vs. $i+1$ usually produces the same pooled output, as long as both fall in the same pooling region, so the network is robust to small translations.
- **Downsamples** the feature map, so deeper layers process compressed representations of larger image regions.

![Two four by four feature maps, the second with its feature shifted by one pixel, both giving the same max-pooled output](figures/pooling.png)

**Figure:** 2×2 max pooling. The strong response (9) moves by one pixel but stays within the same region, so the pooled output does not change.

**Weight sharing as implicit regularization.** A 5×5 convolutional filter has only 25 parameters, regardless of the image size — vastly fewer than a fully-connected layer. For a 28×28 MNIST image, a CNN with 6 5×5 filters uses $5 \cdot 5 \cdot 6 = 150$ weights in its first layer (plus 6 biases). A fully connected layer with just 10 hidden units already has $784 \cdot 10 = 7840$. To match the CNN's $6 \times 24 \times 24 = 3456$ outputs it would need $784 \cdot 3456 \approx 2.7$ million. Weight sharing dramatically reduces the parameter count, both saving memory and making overfitting much harder.

**Architectures that mattered:**

- **LeNet (LeCun, 1998):** stacked convolution → subsampling → convolution → subsampling → convolution → fully connected → output. Trained on MNIST, established the template.
- **AlexNet (2012):** scaled the same template up with GPUs, ReLU, and ImageNet-scale data. ImageNet 1000-class challenge.
- **VGG16 (2014):** 16-layer network, ~92% top-5 accuracy on ImageNet (1000 classes): the correct label is among its five best guesses.

The architectural recipe across all of these: alternate **convolution + ReLU + pooling** to build up features, then finish with a small MLP for classification.

## Autoencoders

An autoencoder is a network trained to reconstruct its own input:

$$x \xrightarrow{\text{encoder}} z \xrightarrow{\text{decoder}} \hat{x}, \qquad \mathcal{L} = \|x - \hat{x}\|^2$$

The hidden layer $z$ is forced through a **bottleneck** dimension smaller than the input — so the network must learn a compressed representation that captures the essential structure of the data. After training, the encoder alone is a learned dimensionality reduction.

![Network that narrows from five inputs to two bottleneck units and widens back to five outputs](figures/autoencoder.png)

**Figure:** An autoencoder. The two-unit bottleneck forces the network to compress the input before reconstructing it.

**Connections you've already seen:**

- If the activations $f$ are the **identity** (linear autoencoder), the optimal solution recovers the **PCA** subspace (Module 4).
- If the encoder outputs the parameters of a posterior $p(z \mid x)$ rather than a single $z$, the model becomes a **variational autoencoder** (VAE; Kingma & Welling, 2013) — a probabilistic, generative version, conceptually parallel to the EM-trained PPCA / FA models from Module 4.

**Applications:** image denoising (corrupt the input, reconstruct the clean target), nonlinear dimensionality reduction (use the learned $z$ as low-dimensional features), generative modeling (sample from the latent distribution and decode).

## Recurrent Neural Networks (RNNs)

**Insight.** Some data are sequential — text, time series, audio. The meaning of a token depends on context from earlier tokens. A feedforward network that sees only one token at a time has no way to use that context.

**Vanilla RNN.** Maintain a *hidden state* $h_t$ that summarizes everything seen so far. At each timestep:

$$h_t = f(W_h h_{t-1} + W_x x_t + b), \qquad z_t = g(W_o h_t + c)$$

The same weights $W_h, W_x$ are reused at every timestep — analogous to weight sharing in CNNs, except across time rather than space.

![A recurrent unit with a loop, and the same unit drawn once per timestep with arrows between hidden states](figures/rnn_unrolled.png)

**Figure:** An RNN drawn as a loop (left) and unrolled in time (right). Every copy uses the same $W_x$, $W_h$, and $W_o$.

**Backpropagation through time (1986).** Unroll the RNN: $h_1 \to h_2 \to \cdots \to h_T$ is a feedforward network with $T$ layers (all sharing the same weights). Apply standard backprop to compute gradients:

$$\frac{\partial E}{\partial W} = \frac{\partial E}{\partial z_T}\frac{\partial z_T}{\partial h_T}\frac{\partial h_T}{\partial h_{T-1}}\cdots \frac{\partial h_1}{\partial W} + \cdots$$

This is the longest path, back to the first timestep. Because $W$ is reused at every step, the full gradient adds one such term per timestep.

The chain product over many timesteps is exactly the source of the **vanishing-gradient problem in time** — long-range dependencies get attenuated as the gradient propagates back through many steps.

**LSTM (Hochreiter & Schmidhuber, 1997).** "Long Short-Term Memory" — replaces the simple recurrent unit with a gated cell. The original had input and output gates. The forget gate was added by Gers, Schmidhuber, and Cummins (2000), and the standard LSTM now has all three:

- **Input gate:** how much of the current input to write into the cell.
- **Forget gate:** how much of the previous cell state to keep.
- **Output gate:** how much of the cell to expose as the hidden state.

Each gate is itself a small sigmoid network. By learning to keep the forget gate near 1 for relevant memories, an LSTM can carry information across hundreds of timesteps or more.

**Attention and Transformers (~2017).** Instead of forcing all context through a single hidden state, *attention* lets the model directly look up relevant earlier positions in the sequence and weight them by relevance. The **Transformer** architecture (Vaswani et al., 2017) is built around attention and has now replaced RNNs/LSTMs in most large-scale language tasks, and is widely used in vision. The large language models behind ChatGPT are Transformers (the "T" in GPT stands for "Transformer").
