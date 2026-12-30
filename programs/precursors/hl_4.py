import re
import math
from collections import Counter

def elements(s):
    return frozenset(re.findall("[A-Z][a-z]?", s))

def core(s):
    return elements(s) - {'H','C','O','N'}

def amounts(formula):
    stack = [Counter()]
    for e,n in re.findall(r'([A-Z][a-z]?|[()])([0-9]*[.]?[0-9]*)',formula):
        v = float(n) if n and n!='.' else 1.0
        if e=='(':
            stack.append(Counter())
        elif e==')' and len(stack)>1:
            sub = stack.pop()
            for k in sub:
                stack[-1][k] += sub[k]*v
        else:
            stack[-1][e] += v
    return stack[0]

def bins(a,x,e):
    m = sum(a[k] for k in sorted(x)) or 1
    return (min(80,round(20*a['O']/m)),round(10*a[e]/m))

def group(e):
    for g in ('Li Na K Rb Cs','Ca Sr Ba','Sc Y La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu',
              'Ti Zr Hf','Nb Ta','Mo W','Fe Co Ni Mn Cr','Zn Cd Mg','Al Ga In','Si Ge','Se Te S',
              'Cl Br I','P As','Sb Bi','Pd Pt','Cu Ag Au','Ru Rh Ir','Sn Pb'):
        if e in g.split():
            return g
    return e

def fit(train):
    rows = {}
    pair = {}
    for formula,routes in sorted(train):
        ox = 'O' in elements(formula)
        x = elements(formula) - {'O'}
        a = amounts(formula)
        groups = frozenset(group(k) for k in x)
        anion = x & {'B','C','N','P','S','F','Cl','Br','I','As','Se','Si'}
        for route in routes:
            joined = {k:tuple(sorted(p for p in set(route) if k in elements(p))) for k in sorted(x)}
            for i,b in joined.items():
                for j,d in joined.items():
                    if i!=j and b and d:
                        pair.setdefault((ox,i,j),Counter())[b,d] += 1
        for e in sorted(x):
            choices = tuple(sorted(tuple(sorted(p for p in set(route) if e in elements(p))) for route in routes))
            if choices:
                o,f = bins(a,x,e)
                weight = 1/len(choices)
                for bundle in choices:
                    if bundle:
                        key = (x-{e},groups,o,f,anion)
                        rows.setdefault((ox,e),{}).setdefault(bundle,Counter())[key] += weight
    return (rows,pair),0,len(train)

def balance(scores,e,a,x,result):
    anchors = x & {'F','Cl','Br','I','P','S','Si','B','As','Se'}
    if e in anchors or e in {'H','N','C'} or not anchors:
        return
    for b in scores:
        supply = set(b) | {p for p in result if e in elements(p)}
        if not supply or not a[e]:
            continue
        mixed = []
        other = []
        for p in sorted(supply):
            linked = elements(p) & anchors
            if linked:
                mixed.append((p,linked))
            else:
                other.append(p)
        if len(mixed)!=1:
            continue
        p,linked = mixed[0]
        c = amounts(p)
        if not c[e]:
            continue
        limit = min(a[k]*c[e]/(c[k]*a[e]) for k in sorted(linked) if c[k]>0) if all(c[k]>0 for k in linked) else 1
        if limit < 0.95 and not other:
            scores[b] *= 0.3
        elif abs(limit-1) < 0.02 and other:
            exclusive = any(all(k not in elements(q) for q in result if q!=p) for k in linked)
            if exclusive:
                scores[b] *= 0.4
        if p in result and p in b:
            scores[b] *= 1.3

def predict(state,formula):
    x = elements(formula) - {'O'}
    ox = 'O' in elements(formula)
    a = amounts(formula)
    groups = frozenset(group(k) for k in x)
    anion = x & {'B','C','N','P','S','F','Cl','Br','I','As','Se','Si'}
    state,pair = state
    choices = {}
    for e in sorted(x):
        rest = x - {e}
        o,f = bins(a,x,e)
        obs = state.get((ox,e),state.get((not ox,e),{}))
        valid = [b for b in obs if all(core(p) <= x for p in b)]
        if not valid:
            continue
        if len(valid)==1:
            choices[e] = {valid[0]:1}
            continue
        def vote(bundle):
            score = 0
            for (y,g,u,v,t),w in obs[bundle].items():
                same = 2*len(rest & y)/(len(rest)+len(y) or 1)
                kind = 2*len(groups & g)/(len(groups)+len(g))
                score += w*math.exp(5*same+2.8*kind+1.35*(t==anion)+1.7/(1+abs(o-u))+1.1/(1+abs(f-v)))
            return score
        choices[e] = {b:vote(b) for b in valid}
    result = set()
    picked = {}
    for e in sorted(choices,key=lambda k:(-max(choices[k].values())/sum(choices[k].values()),k)):
        scores = choices[e]
        for j,t in picked.items():
            counts = pair.get((ox,e,j))
            if counts:
                n = sum(counts.values())
                nd = sum(v for (b,d),v in counts.items() if d==t)
                if nd:
                    for b in scores:
                        nb = sum(v for (u,d),v in counts.items() if u==b)
                        ratio = (counts.get((b,t),0)*n/nd+6)/(nb+6)
                        scores[b] *= ratio**0.8
        balance(scores,e,a,x,result)
        picked[e] = min(scores,key=lambda b:(-scores[b],b))
        result.update(picked[e])
    return sorted(result)
