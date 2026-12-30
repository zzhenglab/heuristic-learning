import numpy as np

def fit(X, y):
    return float(np.mean(y)), 1, 0

def predict(state, X):
    return np.full(len(X), state, dtype=float)
