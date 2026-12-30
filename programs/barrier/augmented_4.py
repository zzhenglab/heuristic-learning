import numpy as np

def outer_entry(values, left, right):
    return values[left, None] * values[right][None, :]

def pair_terms(sim, x, z, position):
    a = x[:, position]
    b = x[:, position + 1]
    c = z[:, position]
    d = z[:, position + 1]
    ac = sim[a[:, None], c]
    bd = sim[b[:, None], d]
    ad = sim[a[:, None], d]
    bc = sim[b[:, None], c]
    return ac + bd, ad + bc, ac * bd + 0.22 * ad * bc

def kernel(x, z):
    electronic = np.array([-0.40, -1.00, -0.85, 0.75, 1.50])
    steric = np.array([-1.68, 1.15, -0.30, 1.00, -0.17])
    donor = np.array([-0.5, -0.5, -0.5, -0.5, 2.0])
    sim = 0.90 * (np.eye(5) - 0.2)
    sim += 0.15 * np.outer(electronic, electronic)
    sim += 0.08 * np.outer(steric, steric)
    sim += 0.05 * np.outer(donor, donor)

    direct_a, swapped_a, pair_a = pair_terms(sim, x, z, 0)
    direct_b, swapped_b, pair_b = pair_terms(sim, x, z, 2)
    alpha = direct_a + 0.36 * swapped_a
    beta = direct_b + 0.24 * swapped_b
    cross = direct_a * direct_b
    cross += 0.13 * (direct_a * swapped_b + swapped_a * direct_b)
    cross += 0.24 * swapped_a * swapped_b

    l1 = np.array([1.40, -0.55, -0.85])
    l2 = np.array([0.0, -1.22, 1.22])
    n1 = np.array([-1.14, -0.80, 0.87, 1.07])
    n2 = np.array([-1.28, 1.51, -0.13, -0.10])
    n3 = np.array([0.0, 0.0, -1.41, 1.41])
    i, j = x[:, 4], z[:, 4]
    u, v = x[:, 5], z[:, 5]
    leaving = 0.90 * outer_entry(l1, i, j) + 0.10 * outer_entry(l2, i, j)
    incoming = 0.60 * outer_entry(n1, u, v)
    incoming += 0.36 * outer_entry(n2, u, v)
    incoming += 0.04 * outer_entry(n3, u, v)
    drive = np.outer(0.60 * l1[i] + 0.80 * n1[u],
                     0.60 * l1[j] + 0.80 * n1[v])
    both = leaving * incoming

    k = 400.0 + 60.0 * leaving + 100.0 * incoming + 12.0 * both
    single_scale = outer_entry(np.array([0.80, 1.0, 1.0, 1.0]), u, v)
    pair_scale = outer_entry(np.array([0.58, 1.0, 1.0, 1.0]), u, v)
    k += (8.5 + 0.94 * incoming + 0.45 * leaving +
          0.36 * drive + 0.21 * both) * alpha * single_scale
    k += (4.4 + 0.77 * incoming + 0.34 * leaving +
          0.24 * drive + 0.17 * both) * beta * single_scale
    k += (1.85 + 0.29 * incoming + 0.16 * leaving +
          0.10 * drive + 0.05 * both) * pair_a * pair_scale
    k += (1.05 + 0.22 * incoming + 0.13 * leaving +
          0.08 * drive + 0.04 * both) * pair_b * pair_scale
    k += (0.78 + 0.15 * incoming + 0.08 * leaving +
          0.06 * drive + 0.03 * both) * cross * pair_scale
    k += (0.22 * pair_a * beta + 0.18 * alpha * pair_b
          + 0.18 * pair_a * pair_b) * pair_scale

    weights = np.array([0.60, 0.60, 0.38, 0.38])
    ex = electronic[x[:, :4]] @ weights
    ez = electronic[z[:, :4]] @ weights
    hx = donor[x[:, :4]].sum(axis=1) * 0.5
    hz = donor[z[:, :4]].sum(axis=1) * 0.5
    k += np.outer(ex, ez) * (1.8 + 0.50 * incoming + 0.72 * drive)
    k += np.outer(hx, hz) * (0.55 * incoming + 0.24 * leaving)

    matched = x[:, 0, None] == z[:, 0]
    near = 0.44 + 0.56 * matched
    close = 0.12 + 0.88 * matched
    for position in range(1, 4):
        matched = x[:, position, None] == z[:, position]
        near *= 0.44 + 0.56 * matched
        close *= 0.12 + 0.88 * matched
    nuc_sim = np.array([[1.0, 0.02, 0.0, 0.0],
                        [0.02, 1.0, 0.15, 0.13],
                        [0.0, 0.15, 1.0, 0.94],
                        [0.0, 0.13, 0.94, 1.0]])
    leave_sim = np.array([[1.0, 0.12, 0.10],
                          [0.12, 1.0, 0.88],
                          [0.10, 0.88, 1.0]])
    local_scale = np.array([0.08, 0.72, 1.0, 1.0])
    near *= outer_entry(local_scale, u, v)
    k += near * (0.45 + 6.20 * nuc_sim[u[:, None], v]
                 + 2.85 * leave_sim[i[:, None], j])
    k += 18.0 * close * outer_entry(np.array([0.0, 1.0, 0.0, 0.0]), u, v)
    return k

def fit(X, y):
    x = X.copy()
    target = y - 25.0
    n = len(x)
    k = np.empty((n, n))
    for start in range(0, n, 192):
        k[start:start + 192] = kernel(x[start:start + 192], x)
    idx = np.arange(n)
    base = k[idx, idx].copy()
    noise = np.array([2.30, 2.40, 1.05, 1.40])[x[:, 5]]
    cutoff = np.array([1.30, 3.35, 3.60, 3.60])[x[:, 5]]
    penalty = noise.copy()
    for step in range(7):
        k[idx, idx] = base + penalty
        coefficients = np.linalg.solve(k, target)
        if step < 6:
            residual = penalty * coefficients
            penalty = noise * np.sqrt(1.0 + (residual / cutoff) ** 2)
    return (x, coefficients), int(n), int(n)

def predict(state, X):
    train, coefficients = state
    result = np.empty(len(X))
    for start in range(0, len(X), 192):
        block = kernel(X[start:start + 192], train)
        result[start:start + 192] = 25.0 + block @ coefficients
    return result
