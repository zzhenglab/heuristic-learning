import numpy as np

def fit(smiles, y):
    return float(np.mean(y))

def predict(state, smiles):
    return np.full(len(smiles), state)
