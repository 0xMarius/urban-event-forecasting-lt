Naive persistence baseline
The simplest possible forecast: "next period = last observed period." In @/c:/Users/Marius/university/term_paper/main.py:110:

python
naive_pred = X_test[:, -1]  # last lag column = most recent known month's count
It's the standard sanity-check baseline in forecasting — if your deep learning model can't beat "just repeat last month," it isn't learning anything useful. Your skill = -0.149 means the MLP is currently worse than this trivial baseline.