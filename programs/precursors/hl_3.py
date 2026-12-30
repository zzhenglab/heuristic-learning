from collections import Counter, defaultdict
import re
import math

ANIONS = set('B C N F Si P S Cl Se Br Te I As'.split())

def elements(f):
    return set(re.findall(r'[A-Z][a-z]?', f)) - {'H'}

def contexts(target):
    return [(), ('O' in target,), ('O' in target, tuple(sorted(target & ANIONS)))]

FAMILIES = ('Li Na K Rb Cs','Be Mg Ca Sr Ba','Sc Y La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu','Ti Zr Hf','V Nb Ta','Cr Mo W','Mn Tc Re','Fe Co Ni','Ru Rh Pd Os Ir Pt','Cu Ag Au','Zn Cd Hg','B Al Ga In Tl','Si Ge Sn Pb','P As Sb Bi','S Se Te','F Cl Br I')
GROUP = {a:i for i,g in enumerate(FAMILIES) for a in g.split()}

NOMINAL = {a:i for i,g in enumerate(('', 'H Li Na K Rb Cs Ag', 'Be Mg Ca Sr Ba Cu Zn Cd Hg Pb Ni Eu', 'B Al Ga In Fe Co Mn Cr Sc Y La Pr Nd Pm Sm Gd Tb Dy Ho Er Tm Yb Lu Bi Sb As', 'C Si Ge Sn Ti Zr Hf Ce Ru Ir Pt', 'P V Nb Ta', 'S Mo W Te')) for a in g.split()}
NOMINAL.update({a:-1 for a in 'F Cl Br I'.split()})
VARIABLE = set('Ti V Cr Mn Fe Co Ni Cu Nb Mo Ru Rh Pd Sn Sb W Ce Eu Pr Pb Bi'.split())

def amounts(f):
    stack = [Counter()]
    for token, n in re.findall(r'([A-Z][a-z]?|[()])([0-9.]*)',f):
        q = float(n or 1)
        if token == '(':
            stack.append(Counter())
        elif token == ')' and len(stack)>1:
            piece = stack.pop()
            for a,v in piece.items():
                stack[-1][a] += v*q
        elif token not in ('H',')'):
            stack[-1][token] += q
    return stack[0]

def valence(d,a):
    if a not in VARIABLE or not d.get('O'):
        return ()
    charge = 2*d['O'] - sum(v*NOMINAL.get(b,3) for b,v in d.items() if b != 'O')
    flex = sum(v for b,v in d.items() if b in VARIABLE)
    delta = charge/(flex or 1)
    return ('valence', max(-4,min(4,round(2*delta))))

def role(d,a):
    total = sum(v for b,v in d.items() if b != 'O') or 1
    frac = d.get(a,0)/total
    return ('role','O' in d, sum(frac>=v for v in (0.05,0.17,0.4,0.6)))

def composition(d):
    o = d.pop('O',0)
    z = sum(d.values()) or 1
    vec = Counter()
    for a,v in d.items():
        vec[a] += 0.58*v/z
        vec[GROUP.get(a,a)] += 0.42*v/z
    return ({a:v**0.5 for a,v in vec.items()},o/z)

def fit(train):
    counts = defaultdict(Counter)
    index = defaultdict(list)
    labels = []
    for i,(f,routes) in enumerate(sorted(train)):
        e = elements(f)
        d = amounts(f)
        val = {a:valence(d,a) for a in e}
        roles = {a:role(d,a) for a in e}
        features, oxygen = composition(d)
        for a,x in features.items():
            index[a,round(6*oxygen),'O' in e].append((i,x))
        row = []
        for route in routes:
            sources = defaultdict(list)
            for ingredient in route:
                for a in (elements(ingredient) & e) - {'O'}:
                    sources[a].append(ingredient)
            for a in sorted(sources):
                    p = tuple(sorted(set(sources[a])))
                    row.append((a,p))
                    counts[a,roles[a]][p] += 1
                    if val[a]:
                        counts[a,val[a]][p] += 1
                    for k in contexts(e):
                        counts[a,k][p] += 1
        labels.append((row,oxygen))
    return (dict(counts),dict(index),labels), 0, len(train)

def predict(state, formula):
    counts,index,labels = state
    out = set()
    target = elements(formula)
    todo = target - {'O'}
    sim = Counter()
    d = amounts(formula)
    val = {a:valence(d,a) for a in target}
    roles = {a:role(d,a) for a in target}
    features, oxygen = composition(d)
    for a,x in features.items():
        for i,y in index.get((a,round(6*oxygen),'O' in target),()):
            sim[i] += x*y
    near = defaultdict(Counter)
    for i,score in sim.most_common(48):
        w = score**7
        for a,p in labels[i][0]:
            near[a][p] += w
    for a in sorted(todo, key=lambda x: (x in ANIONS, x)):
        if any(a in elements(p) for p in out):
            continue
        tables = [counts.get((a,k), {}) for k in contexts(target)]
        probs = Counter()
        for c in tables:
            n = sum(c.values())
            for p in tables[0]:
                probs[p] = (c.get(p,0) + 5*probs[p])/(n+5)
        c = counts.get((a,roles[a]),{})
        n = sum(c.values())
        for p in probs:
            probs[p] = 0.5*probs[p]+0.5*(c.get(p,0)+20*probs[p])/(n+20)
        if val[a]:
            c = counts.get((a,val[a]),{})
            n = sum(c.values())
            for p in probs:
                probs[p] = (c.get(p,0)+25*probs[p])/(n+25)
        def score(p):
            supplied = set()
            for ingredient in p:
                supplied.update(elements(ingredient))
            extra = supplied - target - {'C','N','O'}
            return (len(extra), -(near[a][p]+4*probs[p]), p)
        if probs:
            out.update(min(probs, key=score))
    return sorted(out)
