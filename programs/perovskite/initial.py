import numpy as np

def fit(X, y):
    return (float(np.mean(y)), (), 0)

def predict(state, X):
    params, buffers, retained_rows = state
    return np.full(len(X), params, dtype=float)
