# Adam Optimizer

**Adam** (Adaptive Moment Estimation) is a gradient-descent-based optimization algorithm used to update model weights during training. It's used in your training loop at `@/c:/Users/Marius/university/term_paper/main.py:94`:

```python
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
```

## How it differs from plain SGD

Plain stochastic gradient descent (SGD) updates every weight by the same fixed step size (`lr`) in the direction of the gradient: `w -= lr * grad`. Adam improves on this by maintaining **per-parameter adaptive learning rates**, computed from two running averages of past gradients:

- **First moment (mean)** — like momentum, smooths out the gradient direction over time so updates aren't erratic from noisy mini-batches.
- **Second moment (uncentered variance)** — tracks how large/volatile each parameter's gradients have been, and scales down the step size for parameters with consistently large gradients (and scales up for ones with small/sparse gradients).

The update rule effectively becomes: `w -= lr * mean_grad / (sqrt(variance_grad) + eps)`.

## Why it's popular as a default choice

- **Fast convergence** on a wide range of problems without much manual learning-rate tuning.
- **Per-parameter adaptivity** helps when different weights need very different step sizes (e.g. weights connected to rarely-activated ReLU units vs. frequently-activated ones).
- It's the standard "just works" choice for prototyping — which is why it's a reasonable pick for this baseline MLP.

## Relevance to your current results

Adam's adaptivity won't fix the underlying scale issue we discussed — if `X`/`y` values are in the tens of thousands, Adam still has to take a very long time (or use tiny effective steps) to move the loss from ~294M MSE downward. Normalizing the inputs would let Adam's default learning rate work far more effectively, since gradients would be in a much more reasonable numeric range.