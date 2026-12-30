import numpy as np

def fit(x, y):
    return float(np.mean(y)), 1, 0

def predict(state, x):
    return np.full(len(x), state, dtype=float)
