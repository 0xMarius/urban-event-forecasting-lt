# Why RMSE Varies Between Runs

The main cause: **no random seed is set**, so both the model's initial weights and the resulting training trajectory differ every time you run `@/c:/Users/Marius/university/term_paper/main.py`.

## Where the randomness comes from

- **Weight initialization**: `nn.Linear(n_in, n_hidden)` and `nn.Linear(n_hidden, 1)` in [MLP.__init__](cci:1://file:///c:/Users/Marius/university/term_paper/main.py:67:4-73:9) (`@/c:/Users/Marius/university/term_paper/main.py:67-77`) initialize their weights/biases using PyTorch's default random init scheme, drawn from PyTorch's global RNG. Without calling `torch.manual_seed(...)` beforehand, this RNG state differs every process run, so you start from a different point in weight-space each time.
- **Different starting point → different local minimum**: since this is a nonlinear model (`ReLU`) trained with gradient descent, different initial weights can converge to different final weight configurations after 500 epochs — even with identical data and hyperparameters — because gradient descent on a nonlinear loss surface isn't guaranteed to land in the same place.

## What's *not* contributing here

- No shuffling: your loop (`@/c:/Users/Marius/university/term_paper/main.py:97-104`) does full-batch training (feeds all of `X_train_t` at once, no mini-batches/shuffling), so batch order isn't a source of randomness in this case.
- No dropout or other stochastic layers in the model.
- No GPU nondeterminism (you're running on CPU based on your terminal output).

## Fix, if you want reproducibility

Add a seed near the top of the script, before the model is created:
```python
torch.manual_seed(42)
```
This fixes PyTorch's global RNG so `nn.Linear`'s weight initialization is identical every run, making results reproducible. Note this won't necessarily improve the RMSE itself — it just makes a given run's result repeatable for debugging/comparison purposes.