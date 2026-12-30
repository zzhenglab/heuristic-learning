from collections import Counter

def fit(train):
    counts = Counter(tuple(sorted(route)) for formula, routes in train for route in routes)
    mode = min(counts, key=lambda route: (-counts[route], route))
    return mode, 0, 0

def predict(state, formula):
    return list(state)
