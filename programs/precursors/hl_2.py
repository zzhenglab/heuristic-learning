import re
from collections import Counter

def elems(s):
    return frozenset(re.findall('[A-Z][a-z]?', s))

def amounts(s):
    stack = [Counter()]
    for e,v in re.findall(r'([A-Z][a-z]?|\(|\))(\d*\.?\d*)',s):
        q = float(v or 1)
        if e == '(':
            stack.append(Counter())
        elif e == ')':
            if len(stack)>1:
                for a,x in stack.pop().items():
                    stack[-1][a] += x*q
        else:
            stack[-1][e] += q
    return stack[0]

FAMILIES = {x:group.split()[0] for group in (
    'Li Na K Rb Cs','Mg Ca Sr Ba Ra','Sc Y La Ce Pr Nd Sm Eu Gd Tb Dy Ho Er Tm Yb Lu',
    'Ti Zr Hf','V Nb Ta','Cr Mo W','Mn Tc Re','Fe Ru Os','Co Rh Ir','Ni Pd Pt',
    'Cu Ag Au','Zn Cd Hg','Al Ga In','Si Ge Sn','As Sb Bi','S Se Te','F Cl Br I'
) for x in group.split()}

def family(j):
    return FAMILIES.get(j,j)

def valence(e,ox):
    if not ox and e in {'P','As','N','Sb'}:
        return -3
    if e in {'Cl','Br','I','F'}:
        return -1
    if e in {'S','Se','Te'}:
        return 6 if ox else -2
    if e in {'Li','Na','K','Rb','Cs','H','Ag'}:
        return 1
    if e in {'Be','Mg','Ca','Sr','Ba','Zn','Cd','Pb','Hg','Cu','Ni','Co','Pd','Pt','Mn','Eu','Sn'}:
        return 2
    if e in {'Ti','Zr','Hf','Si','Ge','C','Ru','Os','Ce','Th','Ir'}:
        return 4
    if e in {'V','Nb','Ta','Sb','As','P','N'}:
        return 5
    if e in {'Mo','W','U','Re'}:
        return 6
    return 3

def keys(t,e,a):
    ox = 'O' in t
    z = sorted(t - {'O','H'})
    n = max(sum(a[j] for j in z),0.00001)
    ratio = round(24*a['O']/n)
    share = round(20*a[e]/n)
    size = 0 if share <= 1 else 1 if share <= 4 else 2
    k = (e,ox)
    ks = [((e,None),0),(k,0)]
    for j in z:
        if j != e:
            ks.append((k+(j,),1))
            ks.append((k+(j,ratio),2))
    ks.append((k+('ratio',ratio),1))
    ks.append((k+('size',size),0.6))
    ks.append((k+('share',share,ratio),1.3))
    families = tuple(sorted(set(family(j) for j in z if j!=e)))
    for g in families:
        ks.append((k+('class',g),0.65))
        ks.append((k+('class',g,ratio),1.3))
    ks.append((k+('mix',families),2))
    ks.append((k+('mix',families,ratio),3))
    ks.append((k+('mix',families,ratio,size),2.5))
    if ox or t & {'S','Se','Te','Cl','F','Br','I','As','P','N'}:
        q = 2*a['O']-sum(valence(j,ox)*a[j] for j in sorted(t-{'O',e}))
        charge = round(max(-4,min(8,q/max(0.0001,a[e])))*2)
        ks.append((k+('charge',charge),2.5))
        ks.append((k+('charge',charge,ratio),2))
        for j in z:
            if j!=e:
                ks.append((k+('charge',charge,j),2))
    others = sorted(t-{'O','H',e})
    for i,j in enumerate(others):
        for b in others[:i]:
            ks.append((k+('triple',j,b),3))
            ks.append((k+('triple',j,b,ratio),4))
    host = tuple(sorted(j for j in z if a[j]/n > 0.1 and j!=e))
    ks.append((k+('host',host,size,ratio),4))
    pattern = tuple(sorted(round(24*a[j]/n) for j in z if j!=e))
    ks.append((k+('pattern',ratio,pattern),3))
    for j in z:
        if j==e:
            continue
        fraction = round(12*a[j]/n)
        rel = round(12*a[e]/max(a[e]+a[j],0.00001))
        ks.append((k+('balance',j,rel),1.8))
        ks.append((k+('quantity',j,fraction,ratio),2.2))
    anions = tuple(sorted(t & {'F','S','Se','Te','B','P','As','N','C','Cl','Br','I','Ge','Si'} - {e}))
    ks.append((k+('anion',anions),1.4))
    ks.append((k+('anion',anions,ratio),2.5))
    sites = Counter()
    for j in z:
        sites[family(j)] += a[j]
    site = family(e)
    occupancy = round(24*sites[site]/n)
    fraction = round(6*a[e]/max(0.00001,sites[site]))
    shape = tuple(sorted((g,round(12*x/n)) for g,x in sites.items() if x/n>0.04))
    ks.append((k+('sites',shape,ratio),4))
    ks.append((k+('occupancy',occupancy,ratio),1.4))
    ks.append((k+('substitution',fraction,occupancy,ratio),1.5))
    for g in sorted(sites):
        if g != site:
            split = round(12*sites[site]/max(sites[site]+sites[g],0.00001))
            ks.append((k+('balanceSite',g,split,ratio),2.6))
    return ks

def fit(train):
    counts = {}
    for f,routes in train:
        t = elems(f)
        a = amounts(f)
        for route in routes:
            source = {p:elems(p) for p in sorted(set(route) - {'O2','H2O'})}
            for e in t - {'O','H'}:
                bundle = tuple(p for p in source if e in source[p])
                if bundle:
                    for k,w in keys(t,e,a):
                        hist = counts.setdefault(k,{})
                        hist[bundle] = hist.get(bundle,0) + 1
    for k,h in counts.items():
        counts[k] = tuple(sorted(h.items()))
    return counts,0,0

def scores(state,t,e,a):
    ks = keys(t,e,a)
    prior = state.get(ks[1][0],state.get(ks[0][0],()))
    n = sum(c for p,c in prior)
    w = {p:0.5*c/n for p,c in prior}
    for k,v in ks[2:]:
        hist = state.get(k)
        if hist:
            scale = v/(sum(c for p,c in hist)+(3 if v>=2 else 8))
            for p,c in hist:
                w[p] += c*scale
    return w

def predict(state, formula):
    t = elems(formula)
    a = amounts(formula)
    todo = set(t) - {'O','H'}
    out = []
    minor = {'S','Se','Te','N','C','B','P','As','F','Cl','Br','I'}
    for e in sorted(todo,key=lambda j:(j in minor,j)):
        if e not in todo and e in minor:
            continue
        counts = scores(state,t,e,a)
        if counts:
            ps = min(counts,key=lambda v:(len(elems(''.join(v))-t-{'O','H','C','N'}),-counts[v],v))
            out.extend(ps)
            todo.difference_update(elems(''.join(ps)))
    return sorted(set(out))
