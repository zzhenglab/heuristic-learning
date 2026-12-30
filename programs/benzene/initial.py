import numpy as np

def fit(X, y):
    return np.array([y.mean()]), 1, 0

def predict(state, X):
    return np.full(len(X), state[0])
