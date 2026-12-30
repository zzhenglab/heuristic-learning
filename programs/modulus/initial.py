import numpy as np

def fit(x, y):
    return (float(np.mean(y)),), ()

def predict(x, state):
    p, b = state
    return np.full(len(x['v']), p[0])
