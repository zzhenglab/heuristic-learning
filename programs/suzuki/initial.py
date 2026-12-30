def fit(X, y):
    return (float(y.mean()),), (), ()

def predict(state, X):
    learned, buffers, examples = state
    return np.full(len(X), learned[0])
