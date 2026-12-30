import numpy as np

def fit(X, y):
    return (float(np.mean(y)), (), 0)

def predict(state, X):
    mean, aux, retained = state
    return np.full(len(X), mean)
