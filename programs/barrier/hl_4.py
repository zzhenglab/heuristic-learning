import numpy as np

def kernel(X, Z):
    a, b, c, d = [(X[:, i, None] == Z[None, :, i]) - 0.20 for i in range(4)]
    ab = a * b
    cd = c * d
    u = a + b
    v = c + d
    s1 = u + v
    s2 = ab + cd + u * v
    s3 = ab * v + cd * u
    s4 = ab * cd
    K = 500.0 + 7.0 * s1 + s2 + 0.65 * s3 + 0.50 * s4
    l = np.eye(3) - 1.0 / 3.0
    n = np.eye(4) - 0.25
    K += 49.0 * (l[X[:, 4, None], Z[None, :, 4]] + n[X[:, 5, None], Z[None, :, 5]])
    diff = np.array([[1, -1], [-1, 1]])
    l[1:, 1:] -= 0.46 * diff
    n[2:, 2:] -= 0.46 * diff
    n[:2, :2] -= 0.08 * diff
    L = l[X[:, 4, None], Z[None, :, 4]]
    N = n[X[:, 5, None], Z[None, :, 5]]
    K += L * (0.65 * s1 + 0.15 * s2 + 0.035 * s3)
    K += N * (1.6 * s1 + 0.90 * s2 + 0.48 * s3 + 0.26 * s4)
    K += (L * N) * (4.0 + 0.35 * s1 + 0.045 * s2)
    return K

def fit(X, y):
    K = kernel(X, X)
    noise = np.full(len(y), 0.40)
    for step in range(4):
        a = np.linalg.solve(K + np.diag(noise), y)
        noise = 0.40 * np.sqrt(1.0 + ((noise * a) / 0.20) ** 2)
    return (X.copy(), a), len(a), len(X)

def predict(state, X):
    Z, a = state
    return kernel(X, Z) @ a
