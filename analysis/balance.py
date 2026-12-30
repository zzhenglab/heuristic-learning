from collections import Counter
from fractions import Fraction as F
import re
import inorganic as p

def atoms(formula):

    stack = [Counter()]
    end = 0
    for m in re.finditer(r'([A-Z][a-z]?|[()])(\d+(?:\.\d+)?|\.\d+)?', formula):
        if m.start() != end:
            raise ValueError(formula)
        token, digits = m.groups()
        end = m.end()
        count = F(digits or 1)
        if token == '(':
            if digits:
                raise ValueError(formula)
            stack.append(Counter())
        elif token == ')':
            if len(stack) < 2:
                raise ValueError(formula)
            for atom, number in stack.pop().items():
                stack[-1][atom] += count * number
        else:
            stack[-1][token] += count
    if len(stack) != 1 or end != len(formula) or not formula:
        raise ValueError(formula)
    return stack[0]

def allocate(s, a, n):

    s, a, n = map(F, (s, a, n))
    lower, upper = max(F(0), 3 * (n - a) / 4), min(s, 3 * n / 4)
    if lower > upper:
        return []
    ends = []
    for x in sorted({lower, upper}):
        y = n - 4 * x / 3
        masses = {'SiO2': s-x, 'Si3N4': x/3, 'Al2O3': (a-y)/2, 'AlN': y}
        assert min(masses.values()) >= 0
        ends.append({k: v for k, v in masses.items() if v})
    size = min(map(len, ends))
    return [d for d in ends if len(d) == size]

def oxygen_residual(qty, background, allocation):

    oxygen = 2 * allocation.get('SiO2', 0) + 3 * allocation.get('Al2O3', 0)
    if len(set(background.values())) != len(background):
        return None
    for e, formula in background.items():
        at = atoms(formula)
        if set(at) not in ({e, 'O'}, {e, 'C', 'O'}) or e in {'C', 'O'}:
            return None
        if at['C'] and 3 * at['C'] != at['O']:
            return None
        oxygen += qty[e] * (at['O'] - 2 * at['C']) / at[e]
    return oxygen - qty['O']

def compete(state, formula):

    t = p.elements(formula)
    assert {'Si', 'O', 'N'} <= t and state['flags'] == p.FINAL
    try:
        base = p.sources(dict(state, flags='OHXDV'), formula, t)
    except KeyError:
        return [], "missing", None
    background = {e: f for e, f in base.items() if e not in ('Si', 'Al', 'N')}
    fixed = set(background.values())
    if any(p.elements(f) & {'Si', 'Al', 'N'} for f in fixed):
        return [], 'background_conflict', None
    if not (t - {'Si', 'O', 'Al', 'N'} <= set().union(*(p.elements(f) for f in fixed))):
        return [], "missing", None
    b = atoms(formula)
    choices = allocate(b['Si'], b['Al'], b['N'])
    if not choices:
        return [], 'infeasible', None
    residual = oxygen_residual(b, background, choices[0])
    assert all(oxygen_residual(b, background, c) == residual for c in choices)
    answers = [(sorted(fixed | c.keys()), c) for c in choices]
    return answers, ('tie' if len(answers) > 1 else 'unique'), residual
